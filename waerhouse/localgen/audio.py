"""The video-to-audio model as the app sees it: is it chosen, downloaded and runnable, and how its small helper
packages get installed (only when its Download button is pressed). Nothing here loads torch or touches the GPU."""

from __future__ import annotations

import importlib.util
import sys

# Pure-Python helpers the model code imports: {module: pip name}. Installed with --no-deps so pip can never swap the
# GPU build of torch. (Nothing here needs torchaudio, torchvision or torchcodec.)
PACKAGES = {
    "audio": {"einops": "einops"},
    "music": {"einops": "einops", "einx": "einx", "frozendict": "frozendict", "loguru": "loguru", "mpmath": "mpmath",
              "sympy": "sympy", "torch_einops_utils": "torch-einops-utils",
              "vector_quantize_pytorch": "vector-quantize-pytorch"},
    # Kokoro runs through onnxruntime (CPU) with espeak-ng loaded from its own wheel; these are all it imports.
    "voice": {"onnxruntime": "onnxruntime", "espeakng_loader": "espeakng-loader"},
    # LatentSync: torch and diffusers come with local media; the face finder runs through onnxruntime (CPU), the UNet
    # uses einops. No OpenCV, insightface, decord, kornia, mediapipe or torchaudio.
    "lipsync": {"onnxruntime": "onnxruntime", "einops": "einops"},
}
if sys.platform == "win32":
    # --no-deps skips what loguru itself needs on Windows; without these, importing it (and so the music model) fails.
    PACKAGES["music"].update({"colorama": "colorama", "win32_setctime": "win32-setctime"})
AUDIO_PACKAGES = tuple(PACKAGES["audio"].values())


def missing_packages(kind: str = "") -> list[str]:
    """pip names still to install: for "audio" or "music", or both when no kind is given."""
    wanted = {}
    for name in ([kind] if kind in PACKAGES else list(PACKAGES)):
        wanted.update(PACKAGES[name])
    return [pip for module, pip in wanted.items() if importlib.util.find_spec(module) is None]


def audio_state(settings: dict | None) -> tuple[str, str]:
    """('ok' | 'none' | 'download' | 'packages', plain words) for the audio model these settings pick."""
    from waerhouse.features import video_to_audio_enabled
    from waerhouse.localgen.models import audio_preset, preset_ready

    if not video_to_audio_enabled(settings):
        return "none", "Video-to-audio is not available in this build."
    preset = audio_preset(settings)
    if preset is None:
        return "none", "No audio model is selected for this agent."
    if not preset_ready(preset):
        return "download", (f"The audio model ({preset['label']}) isn't downloaded yet. It is about "
                            f"{preset['size_gb']:g} GB: press its Download button in Settings > Local media.")
    if missing_packages("audio"):
        return "packages", ("The audio model's helper package isn't installed yet. Press the audio model's Download "
                            "button in Settings > Local media to install it.")
    return "ok", ""


def music_state(settings: dict | None) -> tuple[str, str]:
    """The same for the music model an agent picks."""
    from waerhouse.localgen.models import music_preset, preset_ready

    preset = music_preset(settings)
    if preset is None:
        return "none", "No music model is selected for this agent."
    if not preset_ready(preset):
        return "download", (f"The music model ({preset['label']}) isn't downloaded yet. It is about "
                            f"{preset['size_gb']:g} GB: press its Download button in Settings > Local media.")
    if missing_packages("music"):
        return "packages", ("The music model's helper packages aren't installed yet. Press the music model's Download "
                            "button in Settings > Local media to install them.")
    return "ok", ""


def voice_state(settings: dict | None) -> tuple[str, str]:
    """The same for the voice model an agent picks."""
    from waerhouse.localgen.models import preset_ready, voice_preset

    preset = voice_preset(settings)
    if preset is None:
        return "none", "No voice model is selected for this agent."
    if not preset_ready(preset):
        return "download", (f"The voice model ({preset['label']}) isn't downloaded yet. It is about "
                            f"{preset['size_gb']:g} GB: press its Download button in Settings > Local media.")
    if missing_packages("voice"):
        return "packages", ("The voice model's helper packages aren't installed yet. Press the voice model's Download "
                            "button in Settings > Local media to install them.")
    return "ok", ""


def lipsync_state(settings: dict | None) -> tuple[str, str]:
    """The same for the lip-sync model an agent picks ('install' when local media itself isn't installed)."""
    from waerhouse.localgen.models import lipsync_preset, preset_ready

    preset = lipsync_preset(settings)
    if preset is None:
        return "none", "No lip-sync model is selected for this agent."
    if not preset_ready(preset):
        return "download", (f"The lip-sync model ({preset['label']}) isn't downloaded yet. It is about "
                            f"{preset['size_gb']:g} GB: press its Download button in Settings > Local media.")
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("diffusers") is None:
        return "install", "Lip sync needs local media installed first (Settings > Local media > Install)."
    if missing_packages("lipsync"):
        return "packages", ("The lip-sync model's helper packages aren't installed yet. Press the lip-sync model's "
                            "Download button in Settings > Local media to install them.")
    return "ok", ""


def listen_state() -> tuple[str, str]:
    """('ok' | 'download', plain words) for the Whisper model (an app-wide choice: downloaded or not)."""
    from waerhouse.localgen.models import DEFAULT_LISTEN, LISTEN_PRESETS, preset_ready

    preset = LISTEN_PRESETS[DEFAULT_LISTEN]
    if not preset_ready(preset):
        return "download", (f"The listening model ({preset['label']}) isn't downloaded. It is about "
                            f"{preset['size_gb']:g} GB: press its Download button in Settings > Local media.")
    return "ok", ""


def install_packages(progress_cb, kind: str = "audio") -> bool:
    """pip install --no-deps for the missing helper packages of one model kind. Lines go to progress_cb."""
    from waerhouse.localgen.install import _stream

    todo = missing_packages(kind)
    for name in todo:
        cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--no-deps", name]
        progress_cb(f"Installing {name}")
        try:
            code = _stream(cmd, progress_cb)
        except Exception as exc:
            progress_cb(type(exc).__name__)
            return False
        if code != 0:
            progress_cb(f"Installing {name} failed.")
            return False
    return not missing_packages(kind)


__all__ = ["AUDIO_PACKAGES", "PACKAGES", "audio_state", "install_packages", "lipsync_state", "listen_state",
           "missing_packages", "music_state", "voice_state"]
