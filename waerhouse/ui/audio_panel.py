"""One agent's Audio tools settings: the model that adds sound to a video, the music model, the voice model (and which
voice it speaks in), the lip-sync model, and who provides them.

Its own panel, shown when the agent's "Audio tools" box is checked (independent of the Media box). Nothing downloads by
itself: each model has a Download button, pressed by the user, and is grayed out once downloaded.
"""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QComboBox, QFormLayout, QPushButton, QWidget

from waerhouse.ui.layout_fit import WrapLabel as QLabel
from waerhouse.ui.workers import CallThread


class AudioPanel(QWidget):
    def __init__(self, client=None, parent=None):
        super().__init__(parent)
        from waerhouse.localgen.models import AUDIO_PRESETS, LIPSYNC_PRESETS, MUSIC_PRESETS, VOICE_PRESETS
        from waerhouse.localgen.voice_pipeline import FEMALE_VOICES, MALE_VOICES, voice_label

        self.client = client
        self._threads: list[CallThread] = []
        self._installed = False
        self._present: dict = {}
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self._form = form
        self.audio_model = QComboBox()
        self.audio_model.setObjectName("audioModel")
        self.audio_model.addItem("None (no sound for videos)", "none")
        for key, row in AUDIO_PRESETS.items():
            self.audio_model.addItem(row["label"], key)
        self.audio_model.setToolTip(
            "Adds sound to a video that is already in the chat. It never does that on its own: only when you ask or "
            "say yes to its offer. About 10 GB, downloaded only when you press its Download button.")
        from waerhouse.features import video_to_audio_enabled

        self.audio_model.currentIndexChanged.connect(self._refresh)
        self._v2a_enabled = video_to_audio_enabled()
        form.addRow("Sound for video", self.audio_model)
        if not self._v2a_enabled:
            form.setRowVisible(self.audio_model, False)
        self.music_model = QComboBox()
        self.music_model.setObjectName("musicModel")
        self.music_model.addItem("None (no music)", "none")
        for key, row in MUSIC_PRESETS.items():
            self.music_model.addItem(row["label"], key)
        self.music_model.setToolTip(
            "Makes music, alone or on a video. Only when you ask for it or say yes to its offer. About 6 GB, "
            "downloaded only when you press its Download button.")
        self.music_model.currentIndexChanged.connect(self._refresh)
        form.addRow("Music", self.music_model)
        self.voice_model = QComboBox()
        self.voice_model.setObjectName("voiceModel")
        self.voice_model.addItem("None (no spoken lines)", "none")
        for key, row in VOICE_PRESETS.items():
            self.voice_model.addItem(row["label"], key)
        self.voice_model.setToolTip(
            "Speaks lines you ask for, alone or over a video (the video's own sound is turned down while it speaks). "
            "Preset voices only, no voice cloning. Small (under half a GB) and runs on the CPU. Downloaded only when "
            "you press its Download button.")
        self.voice_model.currentIndexChanged.connect(self._refresh)
        form.addRow("Voice", self.voice_model)
        self.voice_name = QComboBox()
        self.voice_name.setObjectName("voiceName")
        for name in FEMALE_VOICES + MALE_VOICES:
            self.voice_name.addItem(voice_label(name), name)
        self.voice_name.setToolTip("Which voice this agent speaks in (its default; a request can ask for another).")
        form.addRow("Speaking voice", self.voice_name)
        self.lipsync_model = QComboBox()
        self.lipsync_model.setObjectName("lipsyncModel")
        self.lipsync_model.addItem("None (no lip sync)", "none")
        for key, row in LIPSYNC_PRESETS.items():
            self.lipsync_model.addItem(row["label"], key)
        self.lipsync_model.setToolTip(
            "Redraws the mouth of the face in a video so it matches a voice line (yours from the voice model, or the "
            "clip's own sound). Only when you ask for lip sync or say yes to its offer. About 5.5 GB, needs about 18 GB "
            "of graphics memory, and takes a few minutes per few seconds of video. Downloaded only when you press its "
            "Download button.")
        self.lipsync_model.currentIndexChanged.connect(self._refresh)
        form.addRow("Lip sync", self.lipsync_model)
        self.provider = QComboBox()
        self.provider.setObjectName("audioProvider")
        for label, value in (("Automatic (the chat model's own if it can, else the local model)", "auto"),
                             ("The chat model's own", "native"), ("A model on this computer", "local"),
                             ("Cloud service", "cloud")):
            self.provider.addItem(label, value)
        form.addRow("Provided by", self.provider)
        self.note = QLabel("Sound, music, spoken lines and lip sync are made only when you ask. "
                           "Place your own local audio models in the Models folder, or use a cloud/native provider.")
        self.note.setObjectName("audioNote")
        self.note.setWordWrap(True)
        form.addRow("", self.note)
        self.status = QLabel("")
        self.status.setObjectName("audioDownloadStatus")
        form.addRow("", self.status)
        self._form.setRowVisible(self.status, False)
        self._refresh()

    # --- values ---

    @staticmethod
    def _select(combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        combo.setCurrentIndex(index if index >= 0 else 0)

    def load(self, gen: dict, provider: str = "auto") -> None:
        self._select(self.audio_model, str((gen or {}).get("local_audio_model") or "none"))
        self._select(self.music_model, str((gen or {}).get("local_music_model") or "none"))
        self._select(self.voice_model, str((gen or {}).get("local_voice_model") or "none"))
        self._select(self.voice_name, str((gen or {}).get("local_voice") or "af_heart"))
        self._select(self.lipsync_model, str((gen or {}).get("local_lipsync_model") or "none"))
        self._select(self.provider, provider or "auto")
        self._refresh()

    def values(self) -> dict:
        return {"local_audio_model": (self.audio_model.currentData() or "none") if self._v2a_enabled else "none",
                "local_music_model": self.music_model.currentData() or "none",
                "local_voice_model": self.voice_model.currentData() or "none",
                "local_voice": self.voice_name.currentData() or "af_heart",
                "local_lipsync_model": self.lipsync_model.currentData() or "none"}

    def provider_value(self) -> str:
        return self.provider.currentData() or "auto"

    # --- downloads ---

    def apply_status(self, status: dict) -> None:
        status = status or {}
        self._installed = bool(status.get("installed"))
        self._present = status.get("present") or {}
        self._refresh()

    def _refresh(self, *_args) -> None:
        self._form.setRowVisible(self.voice_name, (self.voice_model.currentData() or "none") != "none")

    def _say(self, text: str) -> None:
        self.status.setText(text)
        self._form.setRowVisible(self.status, bool(text))

    def _download(self, kind: str) -> None:
        if not self._installed or self.client is None:
            return
        combo = {"audio": self.audio_model, "music": self.music_model, "voice": self.voice_model,
                 "lipsync": self.lipsync_model}[kind]
        from waerhouse.localgen.models import AUDIO_PRESETS

        chosen = combo.currentData() or {"audio": next(iter(AUDIO_PRESETS), ""), "music": "acestep", "voice": "kokoro",
                                         "lipsync": "latentsync"}[kind]
        self._say("Starting the download…")
        thread = CallThread(lambda: self.client.local_media_download(kind, chosen, None))
        self._threads.append(thread)
        thread.done.connect(self._guard(lambda job: self._watch((job or {}).get("id") or "")))
        thread.failed.connect(self._guard(lambda message: self._say(str(message))))
        thread.start()

    def _watch(self, job_id: str) -> None:
        if not job_id:
            return

        def done(row):
            row = row or {}
            lines = list(row.get("lines") or [])
            last = (lines[-1] if lines else "") or str(row.get("progress") or "")
            if row.get("status") == "running":
                self._say(last or "Downloading…")
                QTimer.singleShot(500, lambda: self._watch(job_id))
                return
            self._say(str(row.get("error") or "") if not row.get("ok") else "Downloaded.")
            self.refresh_status()

        thread = CallThread(lambda: self.client.local_media_job(job_id))
        self._threads.append(thread)
        thread.done.connect(self._guard(done))
        thread.failed.connect(self._guard(lambda message: self._say(str(message))))
        thread.start()

    def refresh_status(self) -> None:
        if self.client is None:
            return
        thread = CallThread(lambda: self.client.local_media_status())
        self._threads.append(thread)
        thread.done.connect(self._guard(lambda status: self.apply_status(status or {})))
        thread.failed.connect(self._guard(lambda _message: None))
        thread.start()

    _stopped = False

    def _guard(self, fn):
        """A background answer that arrives after the window closed must not touch widgets that are gone."""
        def call(*args):
            if self._stopped:
                return
            try:
                fn(*args)
            except RuntimeError as exc:  # the window's widgets were deleted under a late answer
                if "already deleted" not in str(exc):  # PySide6: "Internal C++ object (...) already deleted."
                    raise
        return call

    def stop(self) -> None:
        self._stopped = True
        for thread in self._threads:
            thread.wait(1500)
