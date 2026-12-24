"""An image edit on a picture attached to the same message: the attachment is the source, an edit is never silently
replaced by a brand-new picture, and uploaded photos get no sexual/nude edits (they may show real people).

Mocks only: flat-colour PNGs and fake backends; no GPU, no real generation, no people in any test image.
"""

from __future__ import annotations

import base64

from tests.test_long_video_and_wan22 import tool_env  # noqa: F401
from tests.test_reply_edit import _ctx, _Img, _png
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import edit_intent
from waerhouse.providers.base import Turn
from waerhouse.rooms import Run
from waerhouse.tools import builtin


def test_this_wording_refers_to_the_attached_picture():
    for text in ("remove the hat from this", "make this black and white", "add a dog to this picture",
                 "add sunglasses to it", "put a hat on her"):
        assert edit_intent.refers_to_earlier(text), text
    for text in ("draw a red bicycle", "make a sunset photo", "make a new image of a cat"):
        assert not edit_intent.refers_to_earlier(text), text


def test_the_server_makes_an_attached_picture_the_edit_source(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        _profile(host.store.home)
        host.store.upsert_room({"id": "r1", "name": "One", "member_ids": []})
        runs = []
        host.engine.run = lambda room, run, *a, **k: runs.append(run)
        b64 = base64.b64encode(_png("gray")).decode("ascii")
        message = host.post_message("r1", "make this black and white", images=[{"b64": b64}])["message"]
        assert runs and runs[-1].reply_media_id == message["media_id"] == runs[-1].attached_media_id
        # an explicit reply still wins over the attachment
        earlier = message["media_id"]
        host.post_message("r1", "make it night", images=[{"b64": b64}], reply_media_id=earlier)
        assert runs[-1].reply_media_id == earlier and runs[-1].attached_media_id == ""
    finally:
        host.stop() if hasattr(host, "stop") else None


def test_the_room_tells_the_model_the_attachment_id_and_the_tool_edits_it(tmp_path, monkeypatch):
    _profile(tmp_path)
    seen = []
    provider = Scripted([Turn(text="", tool_calls=[]), Turn(text="ok")])
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    orig = provider.chat
    provider.chat = lambda messages=None, **k: (seen.append(list(messages or [])), orig(messages, **k))[1]
    room = _room(store, [_agent("ada", "Ada", reply="always", kind="media")], max_hops=1)
    media = store.save_media(_png("gray"), "image/png")
    store.append_message({"id": "u1", "room_id": "lab", "role": "user", "speaker_id": "user", "speaker_name": "You",
                          "color": "#eee", "text": "make this black and white", "kind": "chat", "media_id": media})
    engine.run(room, Run(id="r1", room_id="lab", reply_media_id=media, attached_media_id=media),
               "make this black and white")
    text = "\n".join(str(m.get("content") or "") for m in seen[0])
    assert f"The user attached a picture to this message (media id {media})" in text
    assert f"[a picture (media id {media})]" in text  # the transcript names the picture's id too


def test_no_reply_and_no_named_id_but_this_wording_still_edits_the_latest_picture(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png("gray"), "image/png")}, user_text="make this black and white",
               latest_media=lambda: "m1")
    result = builtin.tool_make_media(ctx, {"prompt": "black and white version", "kind": "image"})
    assert result.ran and len(prov.calls) == 1 and prov.calls[0][1]  # img2img from the picture, not txt2img


def test_an_uploaded_photo_gets_no_nude_edit_and_nothing_is_generated(tool_env):
    prov = _Img()
    ctx = _ctx(prov, {"m1": (_png("gray"), "image/png")}, user_text="remove the clothes from this",
               reply_media_id="m1", media_origin=lambda media_id: "user")
    result = builtin.tool_make_media(ctx, {"prompt": "the same photo, nude", "kind": "image"})
    assert not result.ran and result.status == "blocked" and not prov.calls
    assert "uploaded photos" in result.notice
    # an ordinary edit of an uploaded photo is fine
    ok_ctx = _ctx(prov, {"m1": (_png("gray"), "image/png")}, user_text="make this black and white",
                  reply_media_id="m1", media_origin=lambda media_id: "user")
    assert builtin.tool_make_media(ok_ctx, {"prompt": "black and white", "kind": "image"}).ran


def test_an_unknown_origin_counts_as_uploaded():
    def broken(_media_id):
        raise RuntimeError("store unavailable")

    assert builtin._uploaded({"media_origin": broken}, "m1") is True
    assert builtin._uploaded({"media_origin": lambda m: "agent"}, "m1") is False


def test_room_media_records_who_posted_it(tmp_path):
    _profile(tmp_path)
    store, _engine_, _events = _engine(tmp_path, {"xai": Scripted([])})
    _room(store, [_agent("ada", "Ada", reply="always")], max_hops=1)
    up = store.save_media(_png("gray"), "image/png")
    made = store.save_media(_png("blue"), "image/png")
    store.append_message({"id": "a", "room_id": "lab", "role": "user", "text": "", "media_id": up})
    store.append_message({"id": "b", "room_id": "lab", "role": "agent", "text": "Made a file.", "media_id": made})
    roles = {m["id"]: m["role"] for m in store.room_media("lab")}
    assert roles == {up: "user", made: "agent"}
