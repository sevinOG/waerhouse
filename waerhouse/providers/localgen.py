"""Built-in Diffusers image and video provider.

media_source is local-diffusers so the output checker is the local vision
model. Call this only through safety.generate.generate_media.
"""

from __future__ import annotations

from waerhouse.providers.base import ProviderError


class LocalMediaProvider:
    kind = "local"
    media_source = "local-diffusers"
    diffusion = True  # a text-to-picture model: it gets the prompt, not the safety rules text

    def __init__(self, session=None, *, engine=None):
        self.session = session
        self.api_key = ""
        self.base_url = ""
        self.model = ""
        if engine is None:
            from waerhouse.localgen.engine import LocalMediaEngine

            engine = LocalMediaEngine.instance()
        self.engine = engine

    def _settings(self) -> dict:
        from waerhouse.localgen.engine import _settings

        return _settings()

    @property
    def image_model(self) -> str:
        from waerhouse.localgen.models import image_preset

        return str(image_preset(self._settings()).get("repo") or "")

    @property
    def video_model(self) -> str:
        from waerhouse.localgen.engine import _vram_gb
        from waerhouse.localgen.models import video_preset

        return str(video_preset(self._settings(), _vram_gb()).get("repo") or "")

    @property
    def last_note(self) -> str:
        """A line for the chat about what the engine changed on its own (e.g. 1.3B used because 14B is missing)."""
        return str(getattr(self.engine, "last_note", "") or "")

    def can_edit(self, kind: str) -> bool:
        """Editing an earlier picture (image-to-image) or continuing from its frame (image-to-video) is built in.
        Whether the model in use has the pipeline for it is only known when it runs (EditUnsupported)."""
        return kind in {"image", "video"}

    def generate_image(self, prompt: str, aspect: str = "", source: bytes | None = None,
                       edit: dict | None = None) -> tuple[bytes, str]:
        """`edit` (with a source): {"mode": "edit" | "inpaint", "strength", "base_strength", "region"}."""
        repo = self.image_model
        extra = {"source": source, "edit": dict(edit or {})} if source else {}
        return self._run(f"diffusers:image:{repo}", "image", lambda: self.engine.generate_image(
            prompt, aspect=aspect, allow_download=False, **extra,
        )), "image/png"

    def planned_preset(self) -> dict:
        """The video preset a run would use now (after the missing-model fallback)."""
        fn = getattr(self.engine, "planned_video_preset", None)
        return dict(fn()) if callable(fn) else {}

    def video_plan_info(self) -> dict:
        """fps and the most frames one run can make, for planning a clip longer than one run."""
        row = self.planned_preset()
        from waerhouse.localgen.models import safe_cap_frames

        return {"fps": int(row.get("fps") or 16), "frames_max": 121 if row.get("family") == "wan22" else 81,
                "safe_cap": safe_cap_frames(row)}

    segment = None  # set by the make_media tool for a part of a longer clip (frames, last frame of the part before)
    chain = None    # set by the make_media tool for a whole clip made in one run (an engine Chain)
    part_callback = None  # called with (done, total) as each part of a chained clip finishes

    @property
    def supports_chain(self) -> bool:
        """The engine can make all parts of a clip in one run with the model kept loaded."""
        return bool(getattr(self.engine, "supports_chain", False))

    def generate_video(self, prompt: str, seconds: int = 6, aspect: str = "") -> tuple[bytes, str]:
        repo = self.video_model
        extra = {"segment": self.segment} if self.segment is not None else {}
        limit = None
        if self.chain is not None and self.supports_chain:
            extra = {"chain": self.chain}
            limit = max(1, len(self.chain.frames))  # the run limit is per part
            try:
                self.engine.part_cb = self.part_callback
            except Exception:
                pass
        try:
            data = self._run(
                f"diffusers:video:{repo}",
                "video",
                lambda: self.engine.generate_video(prompt, seconds=seconds, aspect=aspect, allow_download=False, **extra),
                run_limit_scale=limit,
            )
        finally:
            if limit is not None:
                try:
                    self.engine.part_cb = None
                except Exception:
                    pass
        return data, "video/mp4"

    @property
    def audio_model(self) -> str:
        from waerhouse.localgen.models import audio_preset

        return str((audio_preset(self._settings()) or {}).get("repo") or "")

    def add_audio(self, video: bytes, prompt: str = "") -> tuple[bytes, str]:
        """The clip again, with the sound the agent's own audio model makes for it (a GPU job of its own kind: the
        scheduler unloads chat models first, like any media job)."""
        repo = self.audio_model
        return self._run(f"diffusers:audio:{repo}", "audio", lambda: self.engine.add_audio(
            video, prompt, allow_download=False,
        ), step="audio"), "video/mp4"

    def transcribe(self, video: bytes) -> list[dict]:
        """What is said in a clip (a GPU job of its own kind, queued like any media job)."""
        from waerhouse.localgen.models import DEFAULT_LISTEN, LISTEN_PRESETS

        repo = LISTEN_PRESETS[DEFAULT_LISTEN]["repo"]
        return self._run(f"diffusers:listen:{repo}", "listen", lambda: self.engine.transcribe(
            video, allow_download=False,
        ), step="listen")

    @property
    def music_model(self) -> str:
        from waerhouse.localgen.models import music_preset

        return str((music_preset(self._settings()) or {}).get("repo") or "")

    def make_music(self, prompt: str, lyrics: str = "", seconds: float = 30, video: bytes | None = None) -> tuple[bytes, str]:
        """A track from the agent's own music model (a GPU job of its own kind, queued like any media job), as an mp4 that
        plays in the chat: a plain card with the music, or the given clip with the music on it."""
        repo = self.music_model
        return self._run(f"diffusers:music:{repo}", "music", lambda: self.engine.make_music(
            prompt, lyrics, seconds, video, allow_download=False,
        ), step="music"), "video/mp4"

    @property
    def voice_model(self) -> str:
        from waerhouse.localgen.models import voice_preset

        return str((voice_preset(self._settings()) or {}).get("repo") or "")

    def add_voice(self, text: str, voice: str = "", speed: float = 1.0, start: float = 0.0,
                  video: bytes | None = None) -> tuple[bytes, str]:
        """The words spoken by the agent's own voice model (a job of its own kind, queued like any media job), as an mp4
        that plays in the chat: a plain card with the voice, or the given clip with the voice laid on it."""
        repo = self.voice_model
        return self._run(f"diffusers:voice:{repo}", "voice", lambda: self.engine.add_voice(
            text, voice, speed, start, video, allow_download=False,
        ), step="voice"), "video/mp4"

    @property
    def lipsync_model(self) -> str:
        from waerhouse.localgen.models import lipsync_preset

        return str((lipsync_preset(self._settings()) or {}).get("repo") or "")

    def lip_sync(self, video: bytes, driver: bytes | None = None, start: float = 0.0) -> tuple[bytes, str]:
        """The clip with its face's mouth redrawn to match a voice (the agent's own lip-sync model, a GPU job queued like
        any media job: chat models are unloaded first). `driver` is a voice line to match and lay on from `start`
        seconds; without it the clip's own sound is matched."""
        repo = self.lipsync_model
        return self._run(f"diffusers:lipsync:{repo}", "lipsync", lambda: self.engine.lip_sync(
            video, driver, start, allow_download=False,
        ), step="lipsync"), "video/mp4"

    def _run(self, model_key: str, label: str, fn, run_limit_scale: int | None = None, step: str = "generate"):
        from waerhouse.gpu_scheduler import SchedulerTimeout, get_scheduler
        from waerhouse.gpu_errors import GpuFailure
        from waerhouse.localgen.engine import Busy, ModelMissing

        from waerhouse.localgen.gen_settings import bind_gen, current_gen

        agent_gen = current_gen()
        inner = fn

        def fn():  # the scheduler runs this on its own thread: carry the generating agent's settings over
            with bind_gen(agent_gen):
                return inner()

        base = self.base_url
        if not base:
            # the Ollama address bound for this generation, so loaded chat models can be unloaded
            from waerhouse.safety.output_check import current_context

            base = current_context().ollama_url or ""
        try:
            return get_scheduler().run(
                model_key,
                fn,
                step=step,
                label=label,
                session=self.session,
                base_url=base,
                **({"run_limit_scale": run_limit_scale} if run_limit_scale and run_limit_scale > 1 else {}),
            )
        except GpuFailure as exc:
            raise ProviderError("gpu-reset") from exc
        except Busy as exc:
            raise ProviderError("busy") from exc
        except ModelMissing as exc:
            raise ProviderError(str(exc)) from exc
        except SchedulerTimeout as exc:
            # name why the scheduler gave up: it is not always "the GPU was busy"
            why = str(exc)
            if why == "cancelled":
                raise ProviderError("cancelled") from exc  # the user stopped it: not a busy GPU, no other backend
            raise ProviderError(
                {"unload": "unload-timeout", "queue-timeout": "queue-timeout", "run-timeout": "run-timeout"}.get(why, "busy")
            ) from exc


def _register_output_checker() -> None:
    from waerhouse.safety.output_check import register_checker, small_vl_factory

    register_checker("local-diffusers", small_vl_factory)


_register_output_checker()
