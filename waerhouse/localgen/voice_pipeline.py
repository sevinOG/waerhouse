"""Kokoro-82M text-to-speech for Waerhouse: words in, a 24 kHz voice out. Runs on the CPU through onnxruntime.

Kokoro (Apache-2.0, 82M parameters) is read from the ONNX files the Download button filled (the `onnx-community`
export): the model, its character table and the voice style files. The text is turned into phonemes by espeak-ng
(loaded straight from the `espeakng-loader` package, no phonemizer needed), cut at punctuation so the voice keeps its
pauses, and each sentence is spoken in one model call. Nothing is fetched and no GPU is touched.
"""

from __future__ import annotations

import ctypes
import dataclasses
import json
import re
from pathlib import Path

import numpy as np

SAMPLE_RATE = 24000
MAX_TOKENS = 510                      # the style table has 510 rows; a sentence is cut to fit
PAUSE_S = 0.18                        # between sentences
DEFAULT_VOICE = "af_heart"            # a warm, expressive American female voice (Kokoro's best-rated)
FEMALE_VOICES = ("af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_nova", "af_jessica", "af_kore",
                 "af_river", "af_alloy", "af_aoede", "bf_emma", "bf_isabella", "bf_alice", "bf_lily")
MALE_VOICES = ("am_adam", "am_michael", "am_eric", "am_liam", "am_onyx", "am_puck", "am_echo", "am_fenrir",
               "bm_george", "bm_lewis", "bm_daniel", "bm_fable")
MIN_SPEED, MAX_SPEED = 0.6, 1.5

# espeak's IPA -> the symbols Kokoro's table uses (the same fixes the reference G2P applies to espeak output)
_E2K = [
    ("ʔˌn\u0329", "tn"), ("ʔn\u0329", "tn"), ("ʔn", "tn"), ("ʔ", "t"),
    ("d\u0361ʒ", "ʤ"), ("t\u0361ʃ", "ʧ"), ("a\u0361ɪ", "I"), ("a\u0361ʊ", "W"), ("e\u0361ɪ", "A"),
    ("ɔ\u0361ɪ", "Y"), ("ə\u0361ʊ", "O"), ("o\u0361ʊ", "O"),
    ("dʒ", "ʤ"), ("tʃ", "ʧ"), ("aɪ", "I"), ("aʊ", "W"), ("eɪ", "A"), ("ɔɪ", "Y"), ("əʊ", "O"), ("oʊ", "O"),
    ("ɚ", "əɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɐ", "ə"), ("ɑː", "ɑ"), ("ɔː", "ɔ"), ("iː", "i"), ("uː", "u"),
    ("ᵻ", "ɪ"), ("ɬ", "l"), ("ʲ", ""), ("ː", ""), ("\u0361", ""), ("\u0329", ""), ("\u032a", ""),
]
_PUNCT = ".,!?;:…—\"()“”"
_PIECES = re.compile(r"[^.,!?;:…—\"()“”]+|[.,!?;:…—\"()“”]")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")


@dataclasses.dataclass
class Files:
    model: Path
    tokens: Path
    voices: Path


def files_for(root: Path | None = None) -> Files:
    from waerhouse.localgen.models import local_dir_for

    base = local_dir_for("onnx-community/Kokoro-82M-v1.0-ONNX", root)
    return Files(model=base / "onnx" / "model.onnx", tokens=base / "tokenizer.json", voices=base / "voices")


def voice_names(voices_dir: Path | None = None) -> list[str]:
    """The voice files that exist (or Kokoro's known list when none can be read)."""
    try:
        names = sorted(p.stem for p in Path(voices_dir).glob("*.bin"))
    except (OSError, TypeError):
        names = []
    return names or list(FEMALE_VOICES + MALE_VOICES)


def clean_voice(name: str, available: list[str] | None = None) -> str:
    """A voice name that exists, else the default. Accepts 'af_heart', 'Heart', 'heart (female)'."""
    available = available or list(FEMALE_VOICES + MALE_VOICES)
    text = re.sub(r"[^a-z_]", "", str(name or "").lower().split("(")[0].strip().replace(" ", "_"))
    if text in available:
        return text
    for item in available:
        if item.split("_", 1)[-1] == text:
            return item
    return DEFAULT_VOICE if DEFAULT_VOICE in available else available[0]


def voice_label(name: str) -> str:
    """'af_heart' -> 'Heart (female, American)'."""
    prefix, _, rest = str(name).partition("_")
    accent = {"a": "American", "b": "British"}.get(prefix[:1], "")
    sex = {"f": "female", "m": "male"}.get(prefix[1:2], "")
    return f"{rest.capitalize()} ({', '.join(x for x in (sex, accent) if x)})" if rest else str(name)


def clamp_speed(value) -> float:
    try:
        return max(MIN_SPEED, min(MAX_SPEED, float(value)))
    except (TypeError, ValueError):
        return 1.0


# --- espeak-ng, straight from espeakng_loader ---------------------------------------------------------------------

class Espeak:
    """US-English IPA from espeak-ng through its C library (a clause at a time)."""

    def __init__(self):
        import espeakng_loader

        self.lib = ctypes.cdll.LoadLibrary(str(espeakng_loader.get_library_path()))
        self.lib.espeak_TextToPhonemes.restype = ctypes.c_char_p
        self.lib.espeak_TextToPhonemes.argtypes = [ctypes.POINTER(ctypes.c_char_p), ctypes.c_int, ctypes.c_int]
        self.lib.espeak_SetVoiceByName.argtypes = [ctypes.c_char_p]
        self.lib.espeak_Initialize.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        rate = self.lib.espeak_Initialize(2, 0, str(espeakng_loader.get_data_path()).encode("utf-8"), 0)  # no audio output
        if rate <= 0:
            raise RuntimeError("espeak-ng could not start")
        if self.lib.espeak_SetVoiceByName(b"en-us") != 0:
            raise RuntimeError("espeak-ng has no US English voice")

    def ipa(self, text: str) -> str:
        data = ctypes.c_char_p(text.encode("utf-8"))
        pointer = ctypes.pointer(data)
        out = []
        while pointer.contents.value:
            part = self.lib.espeak_TextToPhonemes(pointer, 1, 2)  # utf-8 text, IPA output
            if part:
                out.append(part.decode("utf-8", "replace"))
        return " ".join(out)


def to_kokoro(ipa: str) -> str:
    for old, new in _E2K:
        ipa = ipa.replace(old, new)
    return ipa


def phonemize(espeak: Espeak, text: str) -> str:
    """Phonemes with the punctuation kept in place (it carries the pauses and the tone)."""
    out = []
    for piece in _PIECES.findall(text):
        if piece in _PUNCT or (len(piece) == 1 and piece in _PUNCT):
            out.append(piece)
        elif piece.strip():
            out.append(to_kokoro(espeak.ipa(piece.strip())))
    return re.sub(r" +([.,!?;:…—])", r"\1", " ".join(out)).strip()


def sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_END.split(re.sub(r"\s+", " ", text or "").strip()) if p.strip()]
    return parts or []


def load_vocab(tokens_file: Path) -> dict[str, int]:
    data = json.loads(Path(tokens_file).read_text(encoding="utf-8"))
    return {str(k): int(v) for k, v in data["model"]["vocab"].items()}


def tokenize(phonemes: str, vocab: dict[str, int]) -> list[int]:
    return [vocab[ch] for ch in phonemes if ch in vocab]


def load_style(voices_dir: Path, name: str) -> np.ndarray:
    raw = np.fromfile(Path(voices_dir) / f"{name}.bin", dtype=np.float32)
    return raw.reshape(-1, 1, 256)


def trim_silence(samples: np.ndarray, threshold: float = 0.005, keep: int = 1200) -> np.ndarray:
    loud = np.flatnonzero(np.abs(samples) > threshold)
    if loud.size == 0:
        return samples
    return samples[max(0, int(loud[0]) - keep): int(loud[-1]) + keep]


class Runner:
    def __init__(self, files: Files):
        self.files = files
        self.session = None
        self.espeak = None
        self.vocab: dict[str, int] = {}

    def load(self) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.files.model), sess_options=options, providers=["CPUExecutionProvider"])
        self.vocab = load_vocab(self.files.tokens)
        self.espeak = Espeak()

    def close(self) -> None:
        self.session = None

    def say(self, text: str, voice: str = DEFAULT_VOICE, speed: float = 1.0) -> np.ndarray:
        """The words as mono float32 samples at SAMPLE_RATE (silence trimmed at both ends)."""
        if self.session is None:
            self.load()
        voice = clean_voice(voice, voice_names(self.files.voices))
        styles = load_style(self.files.voices, voice)
        pieces: list[np.ndarray] = []
        for sentence in sentences(text):
            tokens = tokenize(phonemize(self.espeak, sentence), self.vocab)
            for start in range(0, len(tokens), MAX_TOKENS):
                chunk = tokens[start:start + MAX_TOKENS]
                if not chunk:
                    continue
                style = styles[min(len(chunk), len(styles) - 1)]
                wave = self.session.run(None, {
                    "input_ids": np.array([[0, *chunk, 0]], dtype=np.int64),
                    "style": np.asarray(style, dtype=np.float32),
                    "speed": np.array([clamp_speed(speed)], dtype=np.float32),
                })[0]
                pieces.append(np.asarray(wave, dtype=np.float32).reshape(-1))
                pieces.append(np.zeros(int(PAUSE_S * SAMPLE_RATE), dtype=np.float32))
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        return trim_silence(np.concatenate(pieces[:-1]))
