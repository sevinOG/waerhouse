"""One agent's generation settings: image model, video model, resolution and the quality knobs.

This is the "Media generation" part of the agent window. Settings keeps the app-wide items (the age gate, the safety
rules, the models folder, GPU safe mode) and the model manager with every model's Download button.
"""

from __future__ import annotations

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QLineEdit, QPushButton, QSpinBox, QWidget

from waerhouse.ui.layout_fit import WrapCheckBox as QCheckBox
from waerhouse.ui.layout_fit import WrapLabel as QLabel
from waerhouse.ui.workers import CallThread

IMAGE_MODELS = ("sdxl-base", "sdxl-turbo", "sdxl-lightning", "chroma1-hd", "z-image-turbo")
VIDEO_MODELS = ("wan-2.2-ti2v-5b", "wan-1.3b")


class GenerationPanel(QWidget):
    """The widgets and the values of one agent's `gen` settings."""

    def __init__(self, client=None, parent=None):
        super().__init__(parent)
        self.client = client
        self._threads: list[CallThread] = []
        self._safe_mode = False
        self._local_vram = 0.0
        self._local_installed = False
        self._local_present: dict = {}
        self._is_new = False
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        self._form = form
        self.image_preset = QComboBox()
        self.image_preset.setObjectName("imagePreset")
        self.image_preset.addItem("sdxl-base", "sdxl-base")
        self.image_preset.addItem("sdxl-turbo", "sdxl-turbo")
        self.image_preset.addItem("sdxl-lightning", "sdxl-lightning")
        self.image_preset.addItem("chroma1-hd", "chroma1-hd")
        self.image_preset.addItem("z-image-turbo", "z-image-turbo")
        self.image_preset.currentIndexChanged.connect(self._refresh_download_labels)
        self.image_preset.currentIndexChanged.connect(self._on_image_model_changed)
        form.addRow("Image model", self.image_preset)
        self._img_store: dict = {}
        self._img_shown = ""
        self.image_steps = QSpinBox()
        self.image_steps.setObjectName("imageSteps")
        self.image_steps.setRange(4, 50)
        self.image_steps.valueChanged.connect(self._refresh_image_estimate)
        form.addRow("Image steps", self.image_steps)
        self.image_guidance = QDoubleSpinBox()
        self.image_guidance.setObjectName("imageGuidance")
        self.image_guidance.setRange(0.0, 7.0)
        self.image_guidance.setSingleStep(0.5)
        self.image_guidance.valueChanged.connect(self._refresh_image_estimate)
        form.addRow("Image guidance (CFG)", self.image_guidance)
        self.image_size = QComboBox()
        self.image_size.setObjectName("imageSize")
        for side in (768, 1024, 1280):
            self.image_size.addItem(f"{side} x {side} (longest side {side})", side)
        self.image_size.currentIndexChanged.connect(self._refresh_image_estimate)
        form.addRow("Image resolution", self.image_size)
        self.image_estimate = QLabel("")
        self.image_estimate.setObjectName("imageEstimate")
        self.image_estimate.setWordWrap(True)
        form.addRow("", self.image_estimate)
        self._show_image_family("")  # only the models that have settings of their own show these rows
        self.edit_strength = QDoubleSpinBox()
        self.edit_strength.setObjectName("editStrength")
        self.edit_strength.setRange(0.2, 0.9)
        self.edit_strength.setSingleStep(0.05)
        self.edit_strength.setValue(0.5)
        self.edit_strength.setToolTip("How far an edit of an earlier picture may move away from it (lower = closer to the "
                                      "original). Wording like \"turn it into a painting\" adds a little; an edit of one "
                                      "named part (\"change her shirt\") changes only that part, more boldly.")
        form.addRow("Edit strength", self.edit_strength)
        self.image_repo = QLineEdit()
        self.image_repo.setObjectName("imageRepo")
        self.image_repo.setPlaceholderText("Custom model id")
        self.image_repo.textChanged.connect(lambda _text: self._refresh_download_labels())
        form.addRow("Image repo", self.image_repo)
        self.video_preset = QComboBox()
        self.video_preset.setObjectName("videoPreset")
        self.video_preset.addItem("wan-2.2-ti2v-5b", "wan-2.2-ti2v-5b")
        self.video_preset.addItem("wan-1.3b", "wan-1.3b")
        self.video_preset.currentIndexChanged.connect(self._refresh_download_labels)
        self.video_preset.currentIndexChanged.connect(self._on_video_model_changed)
        form.addRow("Video model", self.video_preset)
        self.video_repo = QLineEdit()
        self.video_repo.setObjectName("videoRepo")
        self.video_repo.setPlaceholderText("Custom model id")
        self.video_repo.textChanged.connect(lambda _text: self._refresh_download_labels())
        form.addRow("Video repo", self.video_repo)
        self._wan_store: dict = {}
        self.wan_quality = QCheckBox("Wan quality preset (recommended)")
        self.wan_quality.setObjectName("wanQuality")
        self.wan_quality.setToolTip("Official Wan2.1 settings: UniPC flow scheduler, a negative prompt, native 832x480.")
        self.wan_quality.setChecked(True)
        self.wan_quality.toggled.connect(self._refresh_wan_estimate)
        form.addRow("", self.wan_quality)
        self.video_steps = QSpinBox()
        self.video_steps.setObjectName("videoSteps")
        self.video_steps.setRange(20, 50)
        self.video_steps.setValue(30)
        self.video_steps.valueChanged.connect(self._refresh_wan_estimate)
        form.addRow("Video steps", self.video_steps)
        self.video_guidance = QDoubleSpinBox()
        self.video_guidance.setObjectName("videoGuidance")
        self.video_guidance.setRange(3.0, 8.0)
        self.video_guidance.setSingleStep(0.5)
        self.video_guidance.setValue(5.0)
        form.addRow("Video guidance", self.video_guidance)
        self.video_shift = QDoubleSpinBox()
        self.video_shift.setObjectName("videoShift")
        self.video_shift.setRange(1.0, 8.0)
        self.video_shift.setSingleStep(0.5)
        self.video_shift.setValue(3.0)
        self.video_shift.setToolTip("flow_shift: 3.0 for 480p (official), 4.0 for 544p, 5.0 for 720p")
        form.addRow("Video flow shift", self.video_shift)
        self.video_frames = QComboBox()
        self.video_frames.setObjectName("videoFrames")
        self._shown_family = "wan21"
        for frames in (33, 49, 81):
            self.video_frames.addItem(f"{frames} frames (~{frames / 16:.1f} s at 16 fps)", frames)
        self.video_frames.currentIndexChanged.connect(self._refresh_wan_estimate)
        form.addRow("Video length", self.video_frames)
        self.video_resolution = QComboBox()
        self.video_resolution.setObjectName("videoResolution")
        self.video_resolution.addItem("832x480 (about 3x faster, lighter on video memory)", "480p")
        self.video_resolution.addItem("960x544 (larger faces, about 1.5x slower; shorter clips in GPU safe mode)", "544p")
        self.video_resolution.addItem("1280x704 (best quality, much slower)", "720p")
        self.video_resolution.setToolTip("Wan 2.2 5B only. The model's native size is 1280x704, but on a 24 GB card that "
                                         "size is very slow and can spill into system memory.")
        self.video_resolution.currentIndexChanged.connect(self._refresh_wan_estimate)
        self.video_resolution.currentIndexChanged.connect(self._shift_for_resolution)
        form.addRow("Video resolution", self.video_resolution)
        self.video_max_seconds = QSpinBox()
        self.video_max_seconds.setObjectName("videoMaxSeconds")
        self.video_max_seconds.setRange(5, 60)
        self.video_max_seconds.setValue(20)
        self.video_max_seconds.setSuffix(" s")
        self.video_max_seconds.setToolTip("The longest video a request can ask for. Videos longer than one run are made in parts.")
        self.video_max_seconds.valueChanged.connect(self._refresh_wan_estimate)
        form.addRow("Longest video", self.video_max_seconds)
        self.video_interpolate = QCheckBox("Slow motion: make at half speed, smooth up to 16 fps (twice the length per part)")
        self.video_interpolate.setObjectName("videoInterpolate")
        form.addRow("", self.video_interpolate)
        self.video_chain_strength = QDoubleSpinBox()
        self.video_chain_strength.setObjectName("videoChainStrength")
        self.video_chain_strength.setRange(0.5, 0.97)
        self.video_chain_strength.setSingleStep(0.05)
        self.video_chain_strength.setValue(0.88)
        self.video_chain_strength.setToolTip("How freely each later part departs from the last frame of the one before (lower = closer, but too low freezes the picture)")
        form.addRow("Part continuity", self.video_chain_strength)
        self.video_expand = QCheckBox("Let the chat model expand video prompts (Wan style)")
        self.video_expand.setObjectName("videoExpand")
        self.video_expand.setChecked(True)
        form.addRow("", self.video_expand)
        self.wan_estimate = QLabel("")
        self.wan_estimate.setObjectName("wanEstimate")
        self.wan_estimate.setWordWrap(True)
        form.addRow("", self.wan_estimate)

        self.download_status = QLabel("")
        self.download_status.setObjectName("genDownloadStatus")
        self.download_image = QPushButton("Download image model")
        self.download_image.setObjectName("downloadImage")
        self.download_image.clicked.connect(lambda: self._download("image"))
        self.download_video = QPushButton("Download video model")
        self.download_video.setObjectName("downloadVideo")
        self.download_video.clicked.connect(lambda: self._download("video"))
        self.download_image.setEnabled(False)
        self.download_video.setEnabled(False)
        form.addRow("", self.download_image)
        form.addRow("", self.download_video)
        form.addRow("", self.download_status)
        self._form.setRowVisible(self.download_status, False)

    # --- loading and reading ---

    def _select_data(self, combo: QComboBox, value: str) -> None:
        index = combo.findData(value)
        if index < 0:
            combo.addItem(value, value)
            index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    def load(self, gen: dict, *, is_new: bool = False) -> None:
        from waerhouse.localgen.gen_settings import normalize_gen

        values = normalize_gen(gen)
        self._is_new = is_new
        self._select_data(self.image_preset, values["local_image_preset"])
        self.image_repo.setText(values["local_image_repo"])
        self._load_image_quality(values)
        self.edit_strength.setValue(float(values.get("local_edit_strength") or 0.5))
        self._select_data(self.video_preset, values["local_video_preset"])
        self.video_repo.setText(values["local_video_repo"])
        self._load_wan_quality(values)
        self._refresh_download_labels()

    def values(self) -> dict:
        """This agent's generation settings, as the agent record stores them."""
        return {
            "local_image_preset": self.image_preset.currentData() or "chroma1-hd",
            "local_image_repo": self.image_repo.text().strip(),
            **self._image_fields(),
            "local_edit_strength": round(float(self.edit_strength.value()), 2),
            "local_video_preset": self.video_preset.currentData() or "wan-2.2-ti2v-5b",
            "local_video_repo": self.video_repo.text().strip(),
            **self._wan_fields(),
        }

    def apply_status(self, status: dict) -> None:
        """What this machine has: the card's memory, which models are downloaded, GPU safe mode."""
        status = status or {}
        gpu = status.get("gpu") or {}
        vram = float(gpu.get("vram_gb") or 0)
        self._local_vram = vram
        self._local_installed = bool(status.get("installed"))
        self._local_present = status.get("present") or {}
        self._safe_mode = bool(status.get("gpu_safe_mode"))
        current = self.video_preset.currentData()
        self.video_preset.blockSignals(True)
        self.video_preset.clear()
        # Every model stays in the list, installed or not. The big ones are left out only on a card too small to run them.
        if vram >= 20:
            self.video_preset.addItem("wan-2.2-ti2v-5b", "wan-2.2-ti2v-5b")
        self.video_preset.addItem("wan-1.3b", "wan-1.3b")
        if vram >= 20:
            self.video_preset.addItem("wan-14b", "wan-14b")
        if current in {"wan-14b", "wan-2.2-ti2v-5b"} and vram < 20:
            self.video_preset.setCurrentIndex(self.video_preset.findData("wan-1.3b"))
        else:
            self._select_data(self.video_preset, current or "wan-2.2-ti2v-5b")
        self.video_preset.blockSignals(False)
        if self._is_new and self._local_present:
            # a new agent starts on the default model when it is there, else on a model that is downloaded
            for combo, kind, order in ((self.image_preset, "image", ("chroma1-hd", "z-image-turbo", "sdxl-base", "sdxl-turbo", "sdxl-lightning")),
                                       (self.video_preset, "video", ("wan-2.2-ti2v-5b", "wan-1.3b", "wan-14b"))):
                have = self._local_present.get(kind) or {}
                if have and not have.get(combo.currentData()):
                    pick = next((key for key in order if have.get(key) and combo.findData(key) >= 0), "")
                    if pick:
                        combo.setCurrentIndex(combo.findData(pick))
        self._on_video_model_changed()
        self._on_image_model_changed()
        self._refresh_download_labels()

    # Wan 2.1 1.3B and Wan 2.2 5B each keep their own steps, guidance, flow shift and length.
    _WAN_KEYS = {
        "wan21": ("local_video_steps", "local_video_guidance", "local_video_flow_shift", "local_video_frames"),
        "wan22": ("local_wan22_steps", "local_wan22_guidance", "local_wan22_flow_shift", "local_wan22_frames"),
    }
    _WAN_FRAMES = {"wan21": (33, 49, 81), "wan22": (49, 81, 121)}
    _WAN_FPS = {"wan21": 16, "wan22": 24}

    def _wan_family(self) -> str:
        return "wan22" if self.video_preset.currentData() == "wan-2.2-ti2v-5b" else "wan21"

    def _widget_values(self) -> list:
        return [int(self.video_steps.value()), float(self.video_guidance.value()), float(self.video_shift.value()),
                int(self.video_frames.currentData() or self._WAN_FRAMES[self._shown_family][0])]

    def _fill_frames(self, family: str) -> None:
        self.video_frames.blockSignals(True)
        self.video_frames.clear()
        fps = self._WAN_FPS[family]
        for frames in self._WAN_FRAMES[family]:
            self.video_frames.addItem(f"{frames} frames (~{frames / fps:.1f} s at {fps} fps)", frames)
        self.video_frames.blockSignals(False)

    def _show_family(self, family: str, values: list | None = None, *, save: bool = True) -> None:
        """Show one model's quality values in the shared controls (the other model's are kept)."""
        old = getattr(self, "_shown_family", "wan21")
        if save and hasattr(self, "_wan_store") and old != family:
            self._wan_store[old] = self._widget_values()
        self._shown_family = family
        self._fill_frames(family)
        values = values or self._wan_store.get(family) or [30, 5.0, 3.0, 33] if family == "wan21" else (
            values or self._wan_store.get(family) or [50, 5.0, 3.0, 121])
        steps, guidance, shift, frames = values
        for widget in (self.video_steps, self.video_guidance, self.video_shift):
            widget.blockSignals(True)
        self.video_steps.setValue(int(steps))
        self.video_guidance.setValue(float(guidance))
        self.video_shift.setValue(float(shift))
        for widget in (self.video_steps, self.video_guidance, self.video_shift):
            widget.blockSignals(False)
        best = min(range(self.video_frames.count()), key=lambda i: abs(int(self.video_frames.itemData(i)) - int(frames)))
        self.video_frames.setCurrentIndex(best)
        self._form.setRowVisible(self.video_resolution, family == "wan22")

    def _shift_for_resolution(self, *_args) -> None:
        """Wan 2.2 5B: flow shift 3.0 at 480p, 5.0 at 720p. Follows the picture size unless a custom value was typed."""
        if self._wan_family() != "wan22":
            return
        want = {"480p": 3.0, "544p": 4.0}.get(self.video_resolution.currentData(), 5.0)
        if float(self.video_shift.value()) in (3.0, 4.0, 5.0):
            self.video_shift.setValue(want)

    def _on_video_model_changed(self, *_args) -> None:
        family = self._wan_family()
        if family != getattr(self, "_shown_family", "wan21"):
            self._show_family(family)
        self._refresh_wan_estimate()

    def _wan_fields(self) -> dict:
        store = dict(getattr(self, "_wan_store", {}))
        store[getattr(self, "_shown_family", "wan21")] = self._widget_values()
        out = {
            "local_wan_quality": self.wan_quality.isChecked(),
            "local_video_expand": self.video_expand.isChecked(),
            "local_video_max_seconds": int(self.video_max_seconds.value()),
            "local_video_interpolate": self.video_interpolate.isChecked(),
            "local_video_chain_strength": float(self.video_chain_strength.value()),
            "local_wan22_resolution": str(self.video_resolution.currentData() or "480p"),
        }
        for family, keys in self._WAN_KEYS.items():
            defaults = [30, 5.0, 3.0, 33] if family == "wan21" else [50, 5.0, 5.0, 121]
            for key, value in zip(keys, store.get(family) or defaults):
                out[key] = value
        return out

    def _load_wan_quality(self, settings: dict) -> None:
        from waerhouse.localgen.models import normalize_video_quality

        values = {**settings, **normalize_video_quality(settings)}
        self.wan_quality.setChecked(bool(values.get("local_wan_quality", True)))
        self._wan_store = {
            family: [values[k] for k in keys] for family, keys in self._WAN_KEYS.items()
        }
        self._show_family(self._wan_family(), self._wan_store[self._wan_family()], save=False)
        self.video_expand.setChecked(bool(values.get("local_video_expand", True)))
        at = self.video_resolution.findData(values.get("local_wan22_resolution") or "480p")
        self.video_resolution.setCurrentIndex(max(0, at))
        from waerhouse.localgen.longvideo import normalize_long_settings

        longer = normalize_long_settings(settings)
        self.video_max_seconds.setValue(int(longer["local_video_max_seconds"]))
        self.video_interpolate.setChecked(bool(longer["local_video_interpolate"]))
        self.video_chain_strength.setValue(float(longer["local_video_chain_strength"]))
        self._refresh_wan_estimate()

    def _refresh_wan_estimate(self, *_args) -> None:
        from waerhouse.localgen.longvideo import estimate_plan_seconds, plan_video
        from waerhouse.localgen.models import estimate_video_seconds, estimate_video_vram_gb, video_preset

        try:
            family = self._wan_family()
            key = "wan-2.2-ti2v-5b" if family == "wan22" else "wan-1.3b"
            fields = self._wan_fields()
            preset = video_preset({**fields, "local_video_preset": key}, 24.0)
            safe = self._safe_mode
            from waerhouse.localgen.models import safe_cap_frames

            cap = safe_cap_frames(preset)
            if safe:
                preset["frames"] = min(int(preset["frames"]), cap)  # GPU safe mode keeps one run's size bounded
            minutes = max(1, round(estimate_video_seconds(preset) / 60))
            fps = int(preset.get("fps") or 16)
            name = (f"Wan 2.2 5B, {preset['width'] if preset['width'] > preset['height'] else preset['height']}x"
                    f"{min(preset['width'], preset['height'])}" if family == "wan22" else
                    "Wan 1.3B, 832x480 (480x832 portrait)")
            length = int(preset["frames"]) / fps
            text = (
                f"{name}, {fps} fps: a {length:.1f} s clip takes about {minutes} min on a 24 GB card and about "
                f"{estimate_video_vram_gb(preset):.0f} GB of video memory (estimates)."
            )
            if safe:
                text += f" GPU safe mode limits one run to {cap} frames; longer videos are made in parts."
            plan = plan_video(15, fields, safe_mode=safe, fps=fps, full_cap=121 if family == "wan22" else 81, safe_cap=cap)
            total = max(1, round(estimate_plan_seconds(plan, preset) / 60))
            text += (f" A 15 s video is made in {plan.parts} part{'s' if plan.parts != 1 else ''}, "
                     f"about {total} min in all.")
            self.wan_estimate.setText(text)
        except Exception:
            self.wan_estimate.setText("")

    # Chroma1-HD and Z-Image Turbo each keep their own steps, guidance and resolution (SDXL has fixed ones).
    _IMG_KEYS = {
        "chroma": ("local_chroma_steps", "local_chroma_guidance", "local_chroma_size"),
        "zimage": ("local_zimage_steps", "local_zimage_guidance", "local_zimage_size"),
    }
    _IMG_FAMILY = {"chroma1-hd": "chroma", "z-image-turbo": "zimage"}

    def _image_family(self) -> str:
        return self._IMG_FAMILY.get(str(self.image_preset.currentData() or ""), "")

    def _image_widget_values(self) -> list:
        return [int(self.image_steps.value()), float(self.image_guidance.value()), int(self.image_size.currentData() or 1024)]

    def _show_image_family(self, family: str, values: list | None = None, *, save: bool = True) -> None:
        from waerhouse.localgen.models import IMAGE_GUIDANCE_RANGE, IMAGE_PRESETS, IMAGE_STEPS_RANGE

        if save and self._img_shown and self._img_shown != family:
            self._img_store[self._img_shown] = self._image_widget_values()
        self._img_shown = family
        for widget in (self.image_steps, self.image_guidance, self.image_size):
            widget.blockSignals(True)
        if family:
            base = IMAGE_PRESETS["chroma1-hd" if family == "chroma" else "z-image-turbo"]
            steps, guidance, size = values or self._img_store.get(family) or [base["steps"], base["guidance"], base["size"]]
            self.image_steps.setRange(*IMAGE_STEPS_RANGE[family])
            low, high = IMAGE_GUIDANCE_RANGE[family]
            self.image_guidance.setRange(low, high)
            self.image_steps.setValue(int(steps))
            self.image_guidance.setValue(float(guidance))
            self.image_guidance.setEnabled(high > low)  # Z-Image Turbo is made for guidance 0
            self.image_guidance.setToolTip("Z-Image Turbo is distilled to run without guidance (always 0)." if high <= low
                                           else "Chroma: 3.0 recommended (it also uses a negative prompt).")
            best = min(range(self.image_size.count()), key=lambda i: abs(int(self.image_size.itemData(i)) - int(size)))
            self.image_size.setCurrentIndex(best)
        for widget in (self.image_steps, self.image_guidance, self.image_size):
            widget.blockSignals(False)
        for widget in (self.image_steps, self.image_guidance, self.image_size, self.image_estimate):
            self._form.setRowVisible(widget, bool(family))

    def _on_image_model_changed(self, *_args) -> None:
        family = self._image_family()
        if family != self._img_shown:
            self._show_image_family(family)
        self._refresh_image_estimate()

    def _image_fields(self) -> dict:
        store = dict(self._img_store)
        if self._img_shown:
            store[self._img_shown] = self._image_widget_values()
        out = {}
        for family, keys in self._IMG_KEYS.items():
            if family in store:
                out.update(dict(zip(keys, store[family])))
        return out

    def _load_image_quality(self, settings: dict) -> None:
        from waerhouse.localgen.models import normalize_image_quality

        values = {**settings, **normalize_image_quality(settings)}
        self._img_store = {family: [values[k] for k in keys] for family, keys in self._IMG_KEYS.items()}
        family = self._image_family()
        self._img_shown = ""
        self._show_image_family(family, self._img_store.get(family), save=False)
        self._refresh_image_estimate()

    def _refresh_image_estimate(self, *_args) -> None:
        from waerhouse.localgen.models import estimate_image_seconds, estimate_image_vram_gb, image_preset

        family = self._image_family()
        if not family:
            self.image_estimate.setText("")
            return
        try:
            key = str(self.image_preset.currentData())
            fields = self._image_fields()
            preset = image_preset({**fields, "local_image_preset": key})
            seconds = estimate_image_seconds(preset)
            name = "Chroma1-HD" if family == "chroma" else "Z-Image Turbo"
            vram = estimate_image_vram_gb(preset)
            text = (f"{name}, {preset['size']}x{preset['size']}, {preset['steps']} steps: about "
                    f"{max(1, round(seconds / 60)) if seconds >= 90 else seconds} "
                    f"{'min' if seconds >= 90 else 's'} per picture and about {vram:.0f} GB of video memory on a "
                    f"24 GB card (estimates).")
            if float(preset.get("vram_gb") or 0) > 20:
                text += f" All of it on the GPU would need about {preset['vram_gb']:.0f} GB, so a 24 GB card uses CPU offload."
            self.image_estimate.setText(text)
        except Exception:
            self.image_estimate.setText("")

    def _refresh_download_labels(self) -> None:
        from waerhouse.localgen.models import IMAGE_PRESETS, UNKNOWN_IMAGE_GB, UNKNOWN_VIDEO_GB, VIDEO_PRESETS

        image_key = self.image_preset.currentData() or "chroma1-hd"
        image_size = float(IMAGE_PRESETS.get(image_key, {}).get("size_gb") or 7)
        if self.image_repo.text().strip():
            image_size = UNKNOWN_IMAGE_GB
        video_key = self.video_preset.currentData() or "wan-2.2-ti2v-5b"
        video_size = float(VIDEO_PRESETS.get(video_key, {}).get("size_gb") or 30)
        if self.video_repo.text().strip():
            video_size = 80.0 if "14b" in self.video_repo.text().lower() else UNKNOWN_VIDEO_GB
        present = self._local_present or {}
        have_image = not self.image_repo.text().strip() and bool((present.get("image") or {}).get(image_key))
        have_video = not self.video_repo.text().strip() and bool((present.get("video") or {}).get(video_key))
        for button, have, label, size, noun in (
            (self.download_image, have_image, "image", image_size, "Image"),
            (self.download_video, have_video, "video", video_size, "Video"),
        ):
            # Downloaded already: grayed out. Otherwise it downloads the model selected right now.
            button.setEnabled(self._local_installed and not have)
            button.setText(f"{noun} model downloaded" if have else f"Download {label} model (~{size:g} GB)")

    def _download(self, kind: str) -> None:
        if not self._local_installed or self.client is None:
            return
        if kind == "image":
            chosen = (self.image_preset.currentData() or "chroma1-hd", self.image_repo.text().strip())
        else:
            chosen = (self.video_preset.currentData() or "wan-2.2-ti2v-5b", self.video_repo.text().strip())
        self._say("Starting the download…")

        def work():
            return self.client.local_media_download(kind, chosen[0], chosen[1])

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(self._guard(lambda job: self._watch((job or {}).get("id") or "")))
        thread.failed.connect(self._guard(lambda message: self._say(str(message))))  # the exact reason (needed vs free space)
        thread.start()

    def _say(self, text: str) -> None:
        self.download_status.setText(text)
        self._form.setRowVisible(self.download_status, bool(text))

    def _watch(self, job_id: str) -> None:
        if not job_id:
            return

        def work():
            return self.client.local_media_job(job_id)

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

        thread = CallThread(work)
        self._threads.append(thread)
        thread.done.connect(self._guard(done))
        thread.failed.connect(self._guard(lambda message: self._say(str(message))))
        thread.start()

    def refresh_status(self) -> None:
        """Ask the host what is downloaded (after a download, or when the window opens)."""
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
