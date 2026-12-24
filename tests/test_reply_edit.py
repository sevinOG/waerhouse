"""Reply to generated media to edit it: UI action, plumbing, scoping, safety, fallbacks. Mocks only, no GPU."""

from __future__ import annotations

import io
import types

import pytest

from tests.test_long_video_and_wan22 import _Local, _clip, _tool_ctx, needs_ffmpeg, tool_env  # noqa: F401
from waerhouse.localgen import engine as eng
from waerhouse.tools import builtin


def _png(color="red", size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


class _Img:
    """A fake image backend; `edit` says whether it can change an earlier picture."""
    media_source = "local-diffusers"
    diffusion = True

    def __init__(self, edit=True, raises_unsupported=False):
        self.calls = []
        self.edit = edit
        self.raises = raises_unsupported
        self.segment = None

    def can_edit(self, kind):
        return self.edit

    def generate_image(self, prompt, aspect="", source=None):
        self.calls.append((prompt, source))
        if source and self.raises:
            raise type("EditUnsupported", (RuntimeError,), {})("no img2img")
        return _png("blue"), "image/png"


class _LocalEdit(_Local):
    def can_edit(self, kind):
        return True


def _ctx(provider, media=None, user_text="make it night", **extra):
    ctx = _tool_ctx(provider, user_text=user_text)
    ctx["media_candidates"] = lambda kind: [("local", provider)]
    ctx["load_media"] = lambda media_id: media[media_id] if media_id in (media or {}) else (_ for _ in ()).throw(KeyError(media_id))
    ctx.update(extra)
    return ctx


def test_image_edit_passes_the_source_and_checks_source_and_result(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png("red"), "image/png")})
    result = builtin.tool_make_media(ctx, {"prompt": "the same scene at night", "kind": "image", "source_media_id": "m1"})
    assert result.ran and result.status == "ok"
    assert prov.calls and prov.calls[0][1] == _png("red")
    assert len(tool_env) == 2  # the source and the result were both checked
    assert "editing the earlier one" in result.for_model


def test_the_reply_target_applies_without_the_model_naming_it(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png(), "image/png")}, reply_media_id="m1")
    builtin.tool_make_media(ctx, {"prompt": "at night", "kind": "image"})
    assert prov.calls[0][1] == _png()


def test_media_outside_this_chat_is_never_used_and_nothing_is_made(tool_env):
    prov = _Img()
    result = builtin.tool_make_media(_ctx(prov, {}), {"prompt": "a house at night", "kind": "image", "source_media_id": "other-room"})
    assert not result.ran and not prov.calls  # nothing from another chat reaches the model, and no silent new picture
    assert "couldn't find" in result.text and result.status == "source_not_found"


def test_an_unsafe_source_is_refused_before_generation(tool_env, monkeypatch):
    prov = _Img()
    monkeypatch.setattr("waerhouse.safety.generate.check_output",
                        lambda data, mime, source="": "unsafe" if data == _png("red") else "")
    result = builtin.tool_make_media(_ctx(prov, {"m1": (_png("red"), "image/png")}),
                                     {"prompt": "a house at night", "kind": "image", "source_media_id": "m1"})
    assert not result.ran and not prov.calls


def test_a_backend_that_cannot_edit_makes_nothing_and_says_so(tool_env):
    prov = _Img(edit=False)
    ctx = _ctx(prov, {"m1": (_png(), "image/png")})
    result = builtin.tool_make_media(ctx, {"prompt": "at night", "kind": "image", "source_media_id": "m1"})
    assert not result.ran and prov.calls == [] and result.status == "edit_unsupported"
    assert "can edit" in result.notice and "new one" in result.text


def test_a_model_without_image_to_image_never_falls_back_to_a_fresh_image(tool_env):
    prov = _Img(raises_unsupported=True)
    ctx = _ctx(prov, {"m1": (_png(), "image/png")})
    result = builtin.tool_make_media(ctx, {"prompt": "at night", "kind": "image", "source_media_id": "m1"})
    assert not result.ran and [c[1] is not None for c in prov.calls] == [True]  # tried the edit; no txt2img after
    assert "can't edit" in result.notice and result.status == "edit_unsupported"


@needs_ffmpeg
def test_video_reply_starts_from_the_source_picture_as_one_part(tool_env):
    local = _LocalEdit(fps=24, frames_max=121)
    ctx = _ctx(local, {"m1": (_png(), "image/png")}, user_text="make it move")
    ctx["settings"] = {"local_video_expand": False}
    result = builtin.tool_make_media(ctx, {"prompt": "the scene comes alive", "kind": "video", "source_media_id": "m1"})
    assert result.ran
    assert len(local.runs) == 1 and local.runs[0][1] is True  # one run, started from the source frame
    assert "earlier picture" in result.for_model


@needs_ffmpeg
def test_video_reply_to_a_clip_starts_from_its_last_frame(tool_env):
    local = _LocalEdit(fps=24, frames_max=121)
    ctx = _ctx(local, {"c1": (_clip(1, color="green"), "video/mp4")}, user_text="continue it")
    ctx["settings"] = {"local_video_expand": False}
    result = builtin.tool_make_media(ctx, {"prompt": "it keeps going", "kind": "video", "source_media_id": "c1"})
    assert result.ran and local.runs[0][1] is True


def test_engine_edit_uses_image_to_image_with_the_source_shape(monkeypatch):
    seen = {}

    class I2I:
        _callback_tensor_inputs = ["latents"]

        def __call__(self, prompt=None, image=None, strength=None, num_inference_steps=None, guidance_scale=None,
                     width=None, height=None, **kw):
            seen.update(image=image, strength=strength, width=width, height=height)
            return types.SimpleNamespace(images=[image])

    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: I2I())
    e = eng.LocalMediaEngine()
    preset = {"source": _png(size=(200, 100)), "size": 1024, "multiple": 16}
    runner, call = e._edit_call(object(), preset, {"prompt": "p", "num_inference_steps": 20, "guidance_scale": 5})
    assert (call["width"], call["height"]) == (1024, 512) and call["image"].size == (1024, 512)
    assert call["strength"] == 0.5 and isinstance(runner, I2I)  # edits stay close to the source by default
    _r, turbo = e._edit_call(object(), dict(preset), {"prompt": "p", "num_inference_steps": 1})
    assert turbo["strength"] == 0.95  # one step needs nearly full strength to run at all


def test_engine_without_an_i2i_pipeline_raises_edit_unsupported(monkeypatch):
    monkeypatch.setattr(eng, "_make_i2i", lambda pipe: None)
    with pytest.raises(eng.EditUnsupported):
        eng.LocalMediaEngine()._edit_call(object(), {"source": _png()}, {"num_inference_steps": 10})


def test_generate_media_refuses_a_provider_that_cannot_edit(tool_env):
    from waerhouse.safety.generate import generate_media
    from waerhouse.safety.prompts import SafetyRefusal

    class Plain:
        media_source = "xai"
        diffusion = False

        def generate_image(self, prompt, aspect=""):
            raise AssertionError("must not run")

    with pytest.raises(SafetyRefusal) as err:
        generate_media(Plain(), "x", kind="image", source_image=_png(), **{k: v for k, v in {
            "user_text": "x", "profile": _tool_ctx(_Img())["profile"], "settings": {}, "checker": _tool_ctx(_Img())["checker"]}.items()})
    assert err.value.category == "edit-unsupported"


# --- rooms, server, client, UI ----------------------------------------------------------------------------------


def test_client_and_server_carry_the_reply_media_id(monkeypatch):
    from waerhouse.client import HostClient

    sent = {}
    c = HostClient.__new__(HostClient)
    c.request = lambda method, path, body=None, **kw: sent.update(body=body) or {}
    c.post_message("r1", "t", None, reply_to="a1", reply_media_id="m9")
    assert sent["body"]["reply_media_id"] == "m9" and sent["body"]["reply_to"] == "a1"
    c.post_message("r1", "t")
    assert "reply_media_id" not in sent["body"]
    c.post_message("r1", "t", reply_to="a1", reply_message_id="m3")
    assert sent["body"]["reply_message_id"] == "m3" and sent["body"]["reply_to"] == "a1"
    c.post_message("r1", "t")
    assert "reply_message_id" not in sent["body"]


def test_bubble_reply_on_media_targets_it(qtbot):
    from waerhouse.ui.main_window import Bubble

    got = []
    bubble = Bubble({"role": "agent", "speaker_id": "a1", "speaker_name": "Eche", "media_id": "m1"}, on_reply=got.append,
                    on_media=lambda *a: None)
    qtbot.addWidget(bubble)
    bubble.media_kind = "image"
    bubble.trigger("Reply")
    assert got[0]["media_id"] == "m1" and got[0]["media_kind"] == "image"


def test_room_media_is_scoped_to_the_room_it_was_posted_in(tmp_path):
    from tests.test_rooms import _agent, _engine, _room
    from waerhouse.rooms import Run

    ada = _agent("ada", "Ada")
    store, engine, _log = _engine(tmp_path, [])
    _room(store, [ada])
    store.upsert_room({"id": "other", "name": "Other", "member_ids": ["ada"]})
    mine = store.save_media(_png("red"), "image/png")
    theirs = store.save_media(_png("green"), "image/png")
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "ada", "text": "", "media_id": mine})
    store.append_message({"id": "m2", "room_id": "other", "role": "agent", "speaker_id": "ada", "text": "", "media_id": theirs})
    assert engine._load_room_media("lab", mine)[0] == _png("red")
    with pytest.raises(KeyError):
        engine._load_room_media("lab", theirs)  # another chat's media is not reachable
    with pytest.raises(KeyError):
        engine._load_room_media("lab", "../../etc/passwd")
    run = Run(id="r", room_id="lab", reply_media_id=mine)
    assert engine._reply_media({"id": "lab"}, run)[1] == "image/png"
    assert engine._reply_media({"id": "other"}, run) is None


def test_server_drops_a_reply_media_id_from_another_room(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        store = host.store
        store.upsert_room({"id": "r1", "name": "One", "member_ids": []})
        store.upsert_room({"id": "r2", "name": "Two", "member_ids": []})
        media = store.save_media(_png(), "image/png")
        store.append_message({"id": "x", "room_id": "r2", "role": "agent", "speaker_id": "a", "text": "", "media_id": media})
        host.engine.run = lambda *a, **k: None
        assert host.post_message("r1", "make it night", reply_media_id=media)["message"].get("reply_media_id") is None
        assert host.post_message("r2", "make it night", reply_media_id=media)["message"]["reply_media_id"] == media
    finally:
        host.stop() if hasattr(host, "stop") else None


def test_post_message_stores_a_text_reply_target(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        store = host.store
        store.upsert_room({"id": "r1", "name": "One", "member_ids": ["a1"]})
        store.upsert_room({"id": "r2", "name": "Two", "member_ids": []})
        store.append_message({"id": "t1", "room_id": "r1", "role": "agent", "speaker_id": "a1",
                              "speaker_name": "Gork", "text": "try softer lighting"})
        store.append_message({"id": "t2", "room_id": "r2", "role": "agent", "speaker_id": "a1",
                              "speaker_name": "Gork", "text": "secret from another room"})
        host.engine.run = lambda *a, **k: None
        sent = host.post_message("r1", "yeah do this one", reply_to="a1", reply_message_id="t1")["message"]
        assert sent["reply_to"] == "a1"
        assert sent["reply_message_id"] == "t1"
        assert sent["reply_to_name"] == "Gork"
        assert sent["reply_preview"] == "try softer lighting"
        stored = next(row for row in store.list_messages("r1", limit=50) if row["id"] == sent["id"])
        assert stored["reply_message_id"] == "t1" and stored["reply_to_name"] == "Gork"
        other = host.post_message("r1", "x", reply_message_id="t2")["message"]
        assert not other.get("reply_message_id")
    finally:
        host.stop() if hasattr(host, "stop") else None

