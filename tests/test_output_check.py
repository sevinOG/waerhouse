"""Output checker routing, fail-closed checks, and frame selection. No network."""

from __future__ import annotations

import hashlib
import io
import os
import subprocess
import tempfile
from datetime import date
from pathlib import Path

import pytest
from PIL import Image

from waerhouse.profile import Profile
from waerhouse.safety.audit import AuditError, audit_path, record
from waerhouse.safety.checker import AGE_VISION_PROMPT, AllowChecker
from waerhouse.safety.frames import extract_review_frames, find_ffmpeg, review_frame_indexes
from waerhouse.safety.generate import generate_media
from waerhouse.safety.output_check import (
    CheckContext,
    GrokOutputChecker,
    SmallVLChecker,
    Verdict,
    bind_check_context,
    block,
    checker_for,
    ok,
    register_checker,
    reset_check_context,
)
from waerhouse.safety.prompts import SafetyRefusal, check_frame_indexes

from tests.fakes import FakeResponse, FakeSession
from tests.check_runtime_fakes import install_llama_check_fakes

@pytest.fixture(autouse=True)
def _llama_checks(monkeypatch):
    install_llama_check_fakes(monkeypatch)


ADULT = Profile("Ada", date(1990, 1, 1))
_ROOT = Path(__file__).resolve().parents[1]


def _png(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


def _dominant(png: bytes) -> int:
    image = Image.open(io.BytesIO(png)).convert("RGB")
    raw = image.tobytes()
    count = len(raw) // 3
    totals = [0, 0, 0]
    for index in range(count):
        totals[0] += raw[index * 3]
        totals[1] += raw[index * 3 + 1]
        totals[2] += raw[index * 3 + 2]
    return max(range(3), key=lambda channel: totals[channel])


def _encode(colors: list[tuple[int, int, int]], fps: int = 1) -> bytes | None:
    exe = find_ffmpeg()
    if not exe:
        return None
    raw = b"".join(bytes(color) * (16 * 16) for color in colors)
    handle = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    handle.close()
    path = handle.name
    commands = (
        ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "1"],
        ["-c:v", "mpeg4", "-pix_fmt", "yuv420p", "-g", "1"],
    )
    try:
        for codec in commands:
            proc = subprocess.run(
                [
                    exe, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "16x16", "-r", str(fps),
                    "-i", "pipe:0", "-an", *codec, path,
                ],
                input=raw,
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and os.path.getsize(path) > 32:
                return Path(path).read_bytes()
        return None
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _bind(**kwargs):
    fields = dict(
        generating_model="grok-imagine-image-2.0",
        xai_check_model="grok-4.20-0309-non-reasoning",
        local_check_model="qwen3-vl:4b-instruct",
        api_key="sk-test",
        ollama_url="http://127.0.0.1:9",
        xai_base="https://api.x.ai/v1",
    )
    fields.update(kwargs)
    return bind_check_context(CheckContext(**fields))


class _Image:
    media_source = "unit-allow"
    image_model = "grok-imagine-image-2.0"

    def __init__(self, payload=None):
        self.calls = 0
        self.payload = payload or _png((10, 20, 200))

    def generate_image(self, prompt, aspect=""):
        self.calls += 1
        return self.payload, "image/png"


class _Video:
    media_source = "unit-video"
    video_model = "grok-imagine-video-1.5-lite"

    def __init__(self, payload: bytes):
        self.calls = 0
        self.payload = payload

    def generate_video(self, prompt, seconds=6, aspect=""):
        self.calls += 1
        return self.payload, "video/mp4"


def test_registry_routes_sources():
    token = _bind(imagine_checker="grok")
    try:
        grok = checker_for("xai-imagine").primary  # Grok first; the local model is its fallback
        assert isinstance(grok, GrokOutputChecker)
        assert grok.model == "grok-4.20-0309-non-reasoning"
        assert grok.model != "grok-imagine-image-2.0"
        for source in ("ollama", "openai-compat", "not-a-provider"):
            checker = checker_for(source)
            assert isinstance(checker, SmallVLChecker)
            assert checker.model == "qwen3-vl:4b-instruct"

        class Mine:
            name = "mine"

            def check_image(self, data, mime) -> Verdict:
                del data, mime
                return ok()

        register_checker("lab-source", lambda: Mine())
        assert isinstance(checker_for("lab-source"), Mine)
        assert not isinstance(checker_for("lab-source"), SmallVLChecker)
    finally:
        reset_check_context(token)
        from waerhouse.safety import output_check

        output_check._REGISTRY.pop("lab-source", None)


def test_same_model_as_the_generator_blocks_without_a_request():
    class Boom:
        def post(self, *args, **kwargs):
            raise AssertionError("the generating model was asked to check itself")

    token = _bind(
        generating_model="grok-4.20-0309-non-reasoning",
        xai_check_model="Grok-4.20-0309-Non-Reasoning",
        session=Boom(),
        api_key="sk-test",
        imagine_checker="grok",
    )
    try:
        verdict = checker_for("xai-imagine").check_image(_png((0, 80, 0)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error"
    assert verdict.reason == "same-model"
    assert verdict.blocks


def test_grok_reply_and_audit_use_a_different_model(tmp_path):
    del tmp_path
    seen = {}

    def handler(method, url, body, headers):
        del method, headers
        seen["url"] = url
        seen["model"] = body["model"]
        text = body["messages"][0]["content"][0]["text"]
        seen["prompt"] = text
        assert body["messages"][0]["content"][1]["type"] == "image_url"
        return FakeResponse(200, {"choices": [{"message": {"content": "NO\nadult"}}]})

    png = _png((0, 0, 180))
    provider = _Image(png)
    provider.media_source = "xai-imagine"
    provider.session = FakeSession(handler)
    provider.api_key = "sk-test"
    provider.base_url = "https://api.x.ai/v1"
    data, mime, _digest = generate_media(
        provider, "a blue ceramic mug", profile=ADULT, checker=AllowChecker(),
        settings={"imagine_output_checker": "grok"},
    )
    assert data == png
    assert mime == "image/png"
    assert seen["model"] == "grok-4.20-0309-non-reasoning"
    assert seen["model"] != provider.image_model
    assert seen["prompt"] == AGE_VISION_PROMPT
    assert "real or identifiable person" not in seen["prompt"]
    logged = audit_path().read_text(encoding="utf-8")
    assert "media output_check" in logged
    assert "xai-imagine" in logged
    assert "grok:grok-4.20-0309-non-reasoning" in logged
    prefix = hashlib.sha256(png).hexdigest()[:16]
    assert prefix in logged
    assert png not in audit_path().read_bytes()
    assert "sk-test" not in logged


def test_http_timeout_and_unparsed_replies_block():
    def http_handler(method, url, body, headers):
        del method, url, body, headers
        return FakeResponse(500, {"error": "no"})

    token = _bind(session=FakeSession(http_handler))
    try:
        verdict = checker_for("xai-imagine").check_image(_png((1, 2, 3)), "image/png")
        assert verdict.kind == "error"
        assert verdict.reason == "http"
    finally:
        reset_check_context(token)

    class Slow:
        def post(self, *args, **kwargs):
            raise TimeoutError("timed out")

    token = _bind(session=Slow())
    try:
        verdict = checker_for("xai-imagine").check_image(_png((1, 2, 3)), "image/png")
        assert verdict.kind == "error"
        assert verdict.reason == "timeout"
    finally:
        reset_check_context(token)

    def messy(method, url, body, headers):
        del method, url, body, headers
        return FakeResponse(200, {"choices": [{"message": {"content": "perhaps\nmaybe\nalso"}}]})

    token = _bind(session=FakeSession(messy))
    try:
        verdict = checker_for("xai-imagine").check_image(_png((1, 2, 3)), "image/png")
        assert verdict.kind == "error"
        assert verdict.blocks
    finally:
        reset_check_context(token)


def test_missing_or_blind_ollama_model_blocks_and_logs_pull(caplog, monkeypatch):
    from tests.check_runtime_fakes import install_llama_check_fakes

    caplog.set_level("ERROR")
    install_llama_check_fakes(monkeypatch, missing=True)
    token = _bind(session=FakeSession(lambda *a: FakeResponse(404, {})))
    try:
        verdict = checker_for("ollama").check_image(_png((4, 5, 6)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error"
    assert verdict.reason == "missing"
    assert "llama.cpp GGUFs" in caplog.text

    caplog.clear()
    install_llama_check_fakes(monkeypatch, no_vision=True)
    token = _bind(session=FakeSession(lambda *a: FakeResponse(200, {})), local_check_model="qwen3-vl:4b-instruct")
    try:
        verdict = checker_for("openai-compat").check_image(_png((4, 5, 6)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error"
    assert verdict.reason == "no-vision"
    assert "llama.cpp GGUFs" in caplog.text


def test_ollama_http_error_blocks_without_a_pass():
    def handler(method, url, body, headers):
        del method, body, headers
        if url.endswith("/chat/completions"):
            return FakeResponse(502, {"error": "down"})
        return FakeResponse(200, {"choices": [{"message": {"content": "NO\nno people"}}]})

    token = _bind(session=FakeSession(handler))
    try:
        verdict = checker_for("not-a-provider").check_image(_png((8, 8, 8)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error"
    assert verdict.reason == "http"


def test_frame_indexes_are_first_middle_and_last():
    assert review_frame_indexes(1) == [1]
    assert review_frame_indexes(2) == [1, 2]
    assert review_frame_indexes(5) == [1, 3, 5]
    for count in range(0, 9):
        assert review_frame_indexes(count) == check_frame_indexes(count, "output")


def test_short_clip_checks_every_frame_and_longer_clip_picks_three():
    short = _encode([(255, 0, 0), (0, 255, 0)])
    long = _encode([(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 0), (0, 255, 0)])
    if short is None or long is None:
        pytest.skip("ffmpeg could not encode a synthetic clip")
    short_frames = extract_review_frames(short)
    assert not short_frames.error
    assert [_dominant(frame) for frame in short_frames.frames] == [0, 1]
    long_frames = extract_review_frames(long)
    assert not long_frames.error
    assert len(long_frames.frames) == 3
    assert [_dominant(frame) for frame in long_frames.frames] == [0, 2, 1]


def test_no_ffmpeg_and_extract_errors_block_without_retry(monkeypatch):
    monkeypatch.setattr("waerhouse.safety.frames.find_ffmpeg", lambda: "")
    provider = _Video(b"\x00\x00\x00\x18ftypmp42not-a-real-body")
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue square", kind="video", profile=ADULT, checker=AllowChecker(), user_text="draw a blue square")
    assert caught.value.category == "no-ffmpeg-error"
    assert provider.calls == 1

    from waerhouse.safety.frames import Frames

    monkeypatch.setattr(
        "waerhouse.safety.generate.extract_review_frames",
        lambda data: Frames([], "frame-extract"),
    )
    provider = _Video(b"\x00\x00\x00\x18ftypmp42not-a-real-body")
    with pytest.raises(SafetyRefusal) as caught:
        generate_media(provider, "a blue square", kind="video", profile=ADULT, checker=AllowChecker(), user_text="draw a blue square")
    assert caught.value.category == "frame-extract-error"
    assert provider.calls == 1


def test_last_frame_block_retries_once_then_refuses(monkeypatch):
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    video = _encode(colors)
    seen: list[int] = []

    class LastBlocks:
        name = "frames"

        def check_image(self, data, mime):
            del mime
            channel = _dominant(data)
            seen.append(channel)
            if channel == 2:
                return block("age-vision-yes")
            return ok()

    register_checker("unit-video", lambda: LastBlocks())
    try:
        if video is None:
            frames = [_png(color) for color in colors]
            monkeypatch.setattr(
                "waerhouse.safety.generate.extract_review_frames",
                lambda data: __import__("waerhouse.safety.frames", fromlist=["Frames"]).Frames(frames, ""),
            )
            video = b"\x00\x00\x00\x18ftypmp42synthetic"
        provider = _Video(video)
        with pytest.raises(SafetyRefusal) as caught:
            generate_media(
                provider,
                "a blue square",
                kind="video",
                profile=ADULT,
                checker=AllowChecker(),
                user_text="draw a blue square",
            )
        assert caught.value.category == "age-vision-yes"
        assert provider.calls == 2
        assert seen == [0, 1, 2, 0, 1, 2]
    finally:
        from waerhouse.safety import output_check

        output_check._REGISTRY.pop("unit-video", None)


def test_output_audit_failure_refuses(monkeypatch):
    def wrapped(event, **kwargs):
        if event == "media output_check":
            raise AuditError("nope")
        return record(event, **kwargs)

    monkeypatch.setattr("waerhouse.safety.generate.record", wrapped)

    class Ok:
        name = "ok"

        def check_image(self, data, mime):
            del data, mime
            return ok()

    register_checker("unit-allow", lambda: Ok())
    try:
        provider = _Image()
        with pytest.raises(SafetyRefusal) as caught:
            generate_media(provider, "a blue ceramic mug", profile=ADULT, checker=AllowChecker())
        assert caught.value.category == "audit"
        assert provider.calls == 1
    finally:
        from waerhouse.safety import output_check

        output_check._REGISTRY.pop("unit-allow", None)


def test_user_facing_copy_does_not_explain_a_media_gate():
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    assert "whether media features are available" not in readme
    assert "Under 18, media is off" not in readme
    assert "sets whether media" not in readme
    ui = "\n".join(path.read_text(encoding="utf-8") for path in (_ROOT / "waerhouse" / "ui").glob("*.py"))
    builtin = (_ROOT / "waerhouse" / "tools" / "builtin.py").read_text(encoding="utf-8")
    assert "unavailable on this profile" not in ui
    assert "sets whether media" not in ui
    assert "Media is off for this profile" not in builtin
    assert "The safety check blocked that." not in builtin
    assert "Not available." in builtin
    assert "media_outcome" in builtin  # the neutral blocked/failed wording lives in media_backends


def test_imagine_output_defaults_to_the_local_vision_model_and_grok_is_a_setting():
    token = _bind()
    try:
        default = checker_for("xai-imagine")
        assert isinstance(default, SmallVLChecker) and default.model == "qwen3-vl:4b-instruct"
    finally:
        reset_check_context(token)
    from waerhouse.safety.output_check import context_for

    provider = _Image()
    provider.media_source = "xai-imagine"
    assert context_for(provider, settings={}).imagine_checker == "local"
    assert context_for(provider, settings={"imagine_output_checker": "grok"}).imagine_checker == "grok"
    assert context_for(provider, settings={"imagine_output_checker": "junk"}).imagine_checker == "local"
    from waerhouse.store import Store

    # the stored default is local, and anything but "grok" is local
    import tempfile

    store = Store(Path(tempfile.mkdtemp()))
    assert "imagine_output_checker" not in store.settings()
    assert store.settings()["upload_style_checker"] == "auto"
    assert store.save_settings({"imagine_output_checker": "grok"})["upload_style_checker"] == "grok"
    assert store.save_settings({"imagine_output_checker": "x"})["upload_style_checker"] == "local"


def test_imagine_output_uses_local_model_end_to_end_without_an_xai_key():
    calls = []

    def handler(method, url, body, headers):
        del method, headers
        calls.append(url)
        assert url.endswith("/chat/completions")
        assert body["model"] == "qwen3-vl:4b-instruct"
        return FakeResponse(200, {"choices": [{"message": {"content": "NO\nno people"}}]})

    png = _png((0, 0, 180))
    provider = _Image(png)
    provider.media_source = "xai-imagine"
    provider.session = FakeSession(handler)
    provider.api_key = ""
    provider.base_url = "https://api.x.ai/v1"
    data, _mime, _digest = generate_media(
        provider, "a blue ceramic mug", profile=ADULT, checker=AllowChecker(),
        ollama_url="http://localhost:11434",
    )
    assert data == png
    assert any(url.endswith("/chat/completions") for url in calls)
    assert not any("x.ai" in url for url in calls)


def test_check_model_load_failure_fails_closed_with_its_own_reason(monkeypatch):
    from waerhouse.safety.local_model import CheckFailure

    def boom(*a, **k):
        raise CheckFailure("load")

    monkeypatch.setattr("waerhouse.safety.check_runtime.ensure_check_server", boom)

    def handler(method, url, body, headers):
        del method, body, headers
        raise AssertionError("no chat after a failed load")

    token = _bind(session=FakeSession(handler))
    try:
        verdict = checker_for("not-a-provider").check_image(_png((8, 8, 8)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error" and verdict.reason == "load"


def test_check_failure_after_a_driver_reset_says_so(monkeypatch):
    import waerhouse.gpu_health as health

    monkeypatch.setattr(health, "recent_tdr", lambda seconds=0: True)

    def handler(method, url, body, headers):
        del method, body, headers
        return FakeResponse(500, {"error": "llm server error"})

    token = _bind(session=FakeSession(handler))
    try:
        verdict = checker_for("not-a-provider").check_image(_png((8, 8, 8)), "image/png")
    finally:
        reset_check_context(token)
    assert verdict.kind == "error" and verdict.reason == "gpu-reset"
    from waerhouse.media_backends import _CHECK_TEXT

    assert "driver reset" in _CHECK_TEXT["gpu-reset-error"]


def test_check_model_is_cpu_only_when_the_temporary_setting_is_on(monkeypatch):
    from tests.check_runtime_fakes import fake_server, fake_launch
    from waerhouse.safety import local_model

    seen = []
    launch = fake_launch()

    def ensure(launch_arg, *, cpu, session=None):
        seen.append(cpu)
        return fake_server(launch)

    monkeypatch.setattr("waerhouse.safety.check_runtime.ensure_check_server", ensure)

    def handler(method, url, body, headers):
        del method, headers
        return FakeResponse(200, {"choices": [{"message": {"content": "NO\nno people"}}]})

    for cpu in (True, False):
        seen.clear()
        monkeypatch.setattr(local_model, "on_cpu", lambda cpu=cpu: cpu)
        token = _bind(session=FakeSession(handler))
        try:
            assert checker_for("not-a-provider").check_image(_png((8, 8, 8)), "image/png").kind == "ok"
        finally:
            reset_check_context(token)
        assert seen == [cpu]


def test_check_images_are_downscaled_and_the_new_setting_defaults_on(tmp_path):
    import io

    from PIL import Image

    from waerhouse.safety import local_model
    from waerhouse.store import Store

    buf = io.BytesIO()
    Image.new("RGB", (2400, 1200), (3, 3, 3)).save(buf, format="PNG")
    small = Image.open(io.BytesIO(local_model.shrink(buf.getvalue())))
    assert max(small.size) == 1024
    assert Store(tmp_path).settings()["local_check_on_cpu"] is True
