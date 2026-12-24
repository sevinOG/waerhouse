"""Attachments (several per message, paste, thumbnails with an x) and watching a video (frames + words -> one timestamped
description), shared by user clips, agent clips and the audio tools. Mocks only: no GPU, no network, tiny ffmpeg clips."""

from __future__ import annotations

import base64
import io
import json

import pytest

from tests.av_fixtures import ffmpeg_ok, make_mp4
from tests.test_resilience import Scripted, _engine
from tests.test_rooms import _agent, _profile, _room
from waerhouse import attachments, watch_video as wv
from waerhouse.providers.base import ToolCall, Turn
from waerhouse.rooms import Run

needs_ffmpeg = pytest.mark.skipif(not ffmpeg_ok(), reason="no ffmpeg")


def _png(color="red", size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _b64(raw: bytes) -> dict:
    return {"b64": base64.b64encode(raw).decode("ascii")}


# --- attachments ------------------------------------------------------------------------------------------------------

def test_sniff_reads_the_bytes_not_the_name():
    assert attachments.sniff(_png()) == "image/png"
    assert attachments.sniff(b"\xff\xd8\xff\xe0" + b"0" * 20) == "image/jpeg"
    assert attachments.sniff(b"GIF89a" + b"0" * 20) == "image/gif"
    assert attachments.sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == "image/webp"
    assert attachments.sniff(b"\x00\x00\x00\x18ftypmp42" + b"0" * 8) == "video/mp4"
    assert attachments.sniff(b"\x00\x00\x00\x14ftypqt  " + b"0" * 8) == "video/quicktime"
    assert attachments.sniff(b"\x1a\x45\xdf\xa3" + b"0" * 20) == "video/webm"
    assert attachments.sniff(b"MZ\x90\x00 an exe pretending to be a png") == ""
    assert attachments.sniff(b"") == ""


def test_clean_takes_several_and_refuses_the_whole_message_on_one_bad_file():
    got = attachments.clean([_b64(_png("red")), _b64(_png("blue")), _b64(b"\x00\x00\x00\x18ftypmp42" + b"0" * 30)])
    assert [m for _r, m in got] == ["image/png", "image/png", "video/mp4"]
    with pytest.raises(ValueError, match="only pictures"):
        attachments.clean([_b64(_png()), _b64(b"not media at all")])
    with pytest.raises(ValueError, match="at most"):
        attachments.clean([_b64(_png())] * (attachments.MAX_ATTACHMENTS + 1))
    with pytest.raises(ValueError, match="too large"):
        attachments.clean([_b64(_png() + b"0" * attachments.MAX_IMAGE_BYTES)])
    assert attachments.clean(None) == [] and attachments.clean([]) == []


def test_host_saves_each_attachment_as_media_and_the_age_gate_applies(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        host.engine.run = lambda *a, **k: None
        store = host.store
        store.upsert_room({"id": "r1", "name": "One", "member_ids": []})
        clip = b"\x00\x00\x00\x18ftypmp42" + b"0" * 30
        sent = host.post_message("r1", "look at these", [_b64(_png("red")), _b64(_png("blue")), _b64(clip)])["message"]
        rows = [r for r in store.list_messages("r1") if r.get("media_id")]
        assert len(rows) == 3 and rows[0]["id"] == sent["id"] and rows[0]["text"] == "look at these"
        assert rows[1]["text"] == "" and rows[2]["text"] == ""            # the words once, the rest right after
        assert [store.read_media(r["media_id"])[1] for r in rows] == ["image/png", "image/png", "video/mp4"]
        before = len(store.list_messages("r1"))
        with pytest.raises(ValueError):
            host.post_message("r1", "bad", [_b64(_png()), _b64(b"junk")])
        assert len(store.list_messages("r1")) == before                   # nothing half-saved or posted
    finally:
        host.stop() if hasattr(host, "stop") else None


def test_a_minor_cannot_attach(tmp_path, monkeypatch):
    from datetime import date

    from tests.test_downloads import _host
    from waerhouse.profile import Profile, save_profile

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    try:
        save_profile(tmp_path, Profile("Kid", date(2015, 1, 1)))
        host.engine.run = lambda *a, **k: None
        host.store.upsert_room({"id": "r1", "name": "One", "member_ids": []})
        with pytest.raises(PermissionError):
            host.post_message("r1", "hi", [_b64(_png())])
        assert host.post_message("r1", "just words")["message"]["text"] == "just words"
    finally:
        host.stop() if hasattr(host, "stop") else None


def test_the_models_see_every_picture_of_the_latest_message_only(tmp_path):
    _profile(tmp_path)
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([])})
    _room(store, [_agent("ada", "Ada")])
    ids = {c: store.save_media(_png(c), "image/png") for c in ("red", "green", "blue", "pink")}

    def row(i, text, media, role="user"):
        store.append_message({"id": i, "room_id": "lab", "role": role, "speaker_id": role, "text": text, "media_id": media})

    row("a", "old one", ids["red"])
    row("b", "these two", ids["green"])
    row("c", "", ids["blue"])
    got = engine._latest_images(store.list_messages("lab"))
    assert [base64.b64decode(g["b64"]) for g in got] == [_png("green"), _png("blue")]
    row("d", "later words only", "")
    assert len(engine._latest_images(store.list_messages("lab"))) == 2       # words alone don't hide the last pictures
    assert engine._latest_images([]) is None


# --- watching: sampling ------------------------------------------------------------------------------------------------

def test_stamps_and_even_times():
    assert wv.stamp(0) == "0:00" and wv.stamp(61.4) == "1:01" and wv.stamp(600) == "10:00"
    assert wv.even_times(10, 4) == [1.25, 3.75, 6.25, 8.75]


def test_pick_times_is_capped_sorted_and_scene_aware():
    assert wv.pick_times(0, []) == [0.0]
    even = wv.pick_times(30, [], 8)
    assert len(even) == 8 and even == sorted(even)
    assert len(wv.pick_times(60, [], 100)) <= wv.MAX_FRAMES
    scenes = wv.pick_times(30, [5.0, 12.5, 20.0], 8)
    assert scenes[0] == 0.0 and {5.0, 12.5, 20.0} <= set(scenes)
    many = wv.pick_times(300, [float(t) for t in range(1, 100)], 8)
    assert len(many) == 8 and many[0] == 0.0 and many == sorted(many)
    few = wv.pick_times(30, [10.0], 8)
    assert len(few) >= wv.MIN_FRAMES                                   # topped up so a clip with few cuts is still covered
    assert wv.pick_times(30, [5.0, 12.0], 8, mode="even") == wv.pick_times(30, [], 8)


@needs_ffmpeg
def test_sample_frames_finds_the_cuts_and_reports_the_sound_track():
    frames, duration, has_audio = wv.sample_frames(make_mp4(6.0, cuts=True))
    assert abs(duration - 6.0) < 0.6 and has_audio is False
    assert [round(t) for t, _p in frames][:3] == [0, 2, 4]            # a frame from each colour
    assert all(p.startswith(b"\x89PNG") for _t, p in frames) and len(frames) <= wv.MAX_FRAMES
    even, _d, sound = wv.sample_frames(make_mp4(4.0, sound=True), mode="even")
    assert sound is True and len(even) >= wv.MIN_FRAMES
    assert len(wv.sample_frames(make_mp4(6.0, cuts=True), max_frames=3)[0]) <= 3


def test_a_file_that_is_not_a_video_says_why():
    from waerhouse.localgen.audio_video import AudioVideoError

    with pytest.raises(AudioVideoError):
        wv.sample_frames(b"this is not a video")


# --- watching: the description ----------------------------------------------------------------------------------------

def test_render_gives_length_what_was_seen_and_what_was_heard():
    seen = "[0:00] a red room\n[0:02] a blue room\nOverall: colours change"
    text = wv.render(6, seen, [{"start": 1.2, "end": 2, "text": " hello "}, {"start": 65, "end": 66, "text": "bye"}],
                     has_audio=True, listened=True)
    assert text.startswith("Video, 0:06 long.") and seen in text and "Heard: [0:01] hello; [1:05] bye" in text
    assert "Heard: no speech." in wv.render(6, seen, [], has_audio=True, listened=True)
    assert "not transcribed" in wv.render(6, seen, None, has_audio=True, listened=False)
    assert "no sound track" in wv.render(6, seen, None, has_audio=False, listened=False)
    assert "could not be described" in wv.render(6, "", None, has_audio=False, listened=False)
    assert len(wv.render(6, "x" * 9000, None, has_audio=False, listened=False)) <= 2400


@needs_ffmpeg
def test_watch_passes_timestamped_frames_to_the_vision_call_and_adds_the_words():
    asked = {}

    def describe(frames, prompt):
        asked["frames"], asked["prompt"] = frames, prompt
        return "[0:00] red\n[0:02] blue\nOverall: three colours"

    heard = []
    clip = make_mp4(6.0, cuts=True, sound=True)
    text = wv.watch(clip, describe, transcribe=lambda video: (heard.append(1) or [{"start": 0.5, "end": 1, "text": "hi there"}]))
    assert len(asked["frames"]) >= 3 and "[0:00]" in asked["prompt"] and f"{len(asked['frames'])} frames" in asked["prompt"]
    assert "Overall: three colours" in text and "Heard: [0:00] hi there" in text and heard == [1]
    # no sound track: the transcriber is never asked
    heard.clear()
    wv.watch(make_mp4(3.0), describe, transcribe=lambda video: heard.append(1) or [])
    assert heard == []
    # a vision model that fails still leaves a usable (honest) description; a failing transcriber is skipped
    def boom(*a):
        raise RuntimeError("down")

    text = wv.watch(clip, boom, transcribe=boom)
    assert "could not be described" in text and "not transcribed" in text


def test_the_watch_cache_is_shared_and_safe(tmp_path):
    (tmp_path / "media").mkdir()
    assert wv.cached(tmp_path, "abc123") == ""
    wv.remember(tmp_path, "abc123", "Video, 0:03 long.")
    assert wv.cached(tmp_path, "abc123") == "Video, 0:03 long."
    assert wv.cache_path(tmp_path, "../../etc/passwd").parent == tmp_path / "media"  # a media id can't escape the folder
    assert json.loads(wv.cache_path(tmp_path, "abc123").read_text())["text"].startswith("Video")


def test_listen_run_writes_segments_with_a_fake_pipeline(tmp_path):
    from waerhouse.localgen import listen_run as lr

    assert lr.segments_from({"chunks": [{"timestamp": (0.0, 2.5), "text": " hello "}, {"timestamp": (3, None), "text": ""}]}) == [
        {"start": 0.0, "end": 2.5, "text": "hello"}]
    assert lr.segments_from({"text": " all of it "}) == [{"start": 0.0, "end": 0.0, "text": "all of it"}]
    assert lr.segments_from({}) == []
    if not ffmpeg_ok():
        return
    src, out = tmp_path / "clip.mp4", tmp_path / "out.json"
    src.write_bytes(make_mp4(2.0, sound=True))
    seen = {}

    def factory():
        def run(audio, **kw):
            seen["n"] = len(audio["raw"])
            return {"chunks": [{"timestamp": (0.0, 1.0), "text": "tone"}]}
        return run

    lr.run_listen({"source": str(src), "out": str(out)}, pipeline_factory=factory)
    assert seen["n"] > 16000 and json.loads(out.read_text()) == [{"start": 0.0, "end": 1.0, "text": "tone"}]
    src.write_bytes(make_mp4(2.0))  # silent clip: nothing to transcribe, and no model is built
    lr.run_listen({"source": str(src), "out": str(out)}, pipeline_factory=lambda: (_ for _ in ()).throw(AssertionError("built")))
    assert json.loads(out.read_text()) == []


# --- watching: routing and the safety gate ----------------------------------------------------------------------------

class Viewer:
    """A chat model that reads pictures; records what it was shown."""
    kind = "xai"

    def __init__(self):
        self.images = []
        self.models = []

    def lacks_vision(self, model):
        return False

    def chat(self, messages=None, **kwargs):
        self.images.append(kwargs.get("images"))
        self.models.append(kwargs.get("model"))
        return Turn(text="[0:00] a grey screen\nOverall: nothing happens")


def _watch_room(tmp_path, monkeypatch, provider, *, helper=None, verdict=""):
    _profile(tmp_path)
    monkeypatch.setattr("waerhouse.safety.generate.check_clip", lambda *a, **k: verdict)
    store, engine, _events = _engine(tmp_path, {"xai": provider})
    agent = _agent("ada", "Ada", reply="always")
    room = _room(store, [agent], max_hops=1)
    media = store.save_media(make_mp4(3.0), "video/mp4")
    store.append_message({"id": "v1", "room_id": "lab", "role": "user", "speaker_id": "user", "text": "", "media_id": media})
    monkeypatch.setattr("waerhouse.rooms.RoomEngine._helper_ready", lambda self, model: helper is not None)
    return store, engine, room, media


@needs_ffmpeg
def test_the_agents_own_vision_model_watches_first_and_it_is_cached(tmp_path, monkeypatch):
    from waerhouse.localgen import audio as la

    viewer = Viewer()
    store, engine, room, media = _watch_room(tmp_path, monkeypatch, viewer, helper="qwen3-vl:4b-instruct")
    monkeypatch.setattr(la, "listen_state", lambda: ("download", ""))
    from waerhouse.agents import Agent

    agent = Agent("ada", "Ada", model="grok-4", provider_id="xai")
    assert engine._vision_route(agent, viewer) == ("native", "grok-4")   # native first, even with a helper installed
    watch = engine._watcher("lab", agent, viewer)
    text = watch(media, store.read_media(media)[0])
    assert "Video, 0:03 long." in text and "Overall: nothing happens" in text
    assert viewer.models == ["grok-4"] and len(viewer.images[0]) >= 3 and viewer.images[0][0]["mime"] == "image/png"
    assert watch(media, b"never read again") == text and len(viewer.images) == 1   # the second agent reuses the first watch
    assert json.loads(wv.cache_path(store.home, media).read_text())["text"] == text


def test_a_model_that_cannot_see_falls_back_to_the_installed_helper_or_nothing(tmp_path, monkeypatch):
    from waerhouse.agents import Agent

    class Blind(Viewer):
        def lacks_vision(self, model):
            return True

    blind = Blind()
    _store, engine, _room_row, _media = _watch_room(tmp_path, monkeypatch, blind, helper="qwen3-vl:4b-instruct")
    agent = Agent("ada", "Ada", model="text-only", provider_id="xai")
    assert engine._vision_route(agent, blind) == ("helper", "qwen3-vl:4b-instruct")   # the default helper
    monkeypatch.setattr("waerhouse.rooms.RoomEngine._helper_ready", lambda self, model: False)
    assert engine._vision_route(agent, blind) is None
    assert engine._watch_info("lab", agent, blind) is None                              # nothing to say about watching


def test_the_helper_model_is_the_default_and_can_be_changed(tmp_path):
    _profile(tmp_path)
    store, engine, _events = _engine(tmp_path, {"xai": Scripted([])})
    assert engine._helper_model() == "qwen3-vl:4b-instruct"
    store.save_settings({"vision_helper_model": "qwen3-vl:8b"})
    assert engine._helper_model() == "qwen3-vl:8b"


@needs_ffmpeg
def test_the_clip_passes_the_safety_check_before_anything_watches_it(tmp_path, monkeypatch):
    viewer = Viewer()
    store, engine, _room_row, media = _watch_room(tmp_path, monkeypatch, viewer, verdict="the safety check blocked this clip")
    from waerhouse.agents import Agent
    from waerhouse.safety.prompts import SafetyRefusal

    agent = Agent("ada", "Ada", model="grok-4", provider_id="xai")
    with pytest.raises(SafetyRefusal):
        engine._watcher("lab", agent, viewer)(media, store.read_media(media)[0])
    assert viewer.images == []                                           # the frames never reached a model
    assert wv.cached(store.home, media) == ""


def _tool_context(**extra):
    from waerhouse.profile import Profile

    from datetime import date

    ctx = {"profile": Profile("Ada", date(1990, 1, 1)), "load_media": lambda i: (b"vid", "video/mp4"),
           "latest_video_id": lambda: "m9", "resolve_media": lambda i: i, "watch": lambda i, v: f"seen {i}",
           "say": lambda *_a, **_k: None}
    ctx.update(extra)
    return ctx


def test_the_watch_tool_returns_the_description_and_refuses_what_it_should():
    from waerhouse.safety.prompts import SafetyRefusal
    from waerhouse.tools.builtin import tool_watch_video

    done = tool_watch_video(_tool_context(), {"media_id": "m1"})
    assert done.ran and done.text == "seen m1" and done.for_model == "seen m1"
    assert tool_watch_video(_tool_context(), {}).text == "seen m9"                    # the newest clip when none is named
    assert not tool_watch_video(_tool_context(watch=None), {}).ran                    # nothing can watch right now
    picture = tool_watch_video(_tool_context(load_media=lambda i: (b"png", "image/png")), {"media_id": "m1"})
    assert not picture.ran and picture.status == "source_not_found"
    from datetime import date

    from waerhouse.profile import Profile

    kid = tool_watch_video(_tool_context(profile=Profile("Kid", date(2015, 1, 1))), {})
    assert kid.status == "not_available" and not kid.ran

    def blocked(i, v):
        raise SafetyRefusal("the safety check blocked this clip")

    refused = tool_watch_video(_tool_context(watch=blocked), {})
    assert refused.declined and refused.status == "blocked"

    def broken(i, v):
        raise RuntimeError("x")

    assert tool_watch_video(_tool_context(watch=broken), {}).status == "failed"


@needs_ffmpeg
def test_an_attached_clip_reaches_the_model_as_a_clip_it_can_watch(tmp_path, monkeypatch):
    viewer = Viewer()
    calls = []
    viewer.chat = lambda messages=None, **k: (calls.append(messages), Turn(text="ok"))[1]
    store, engine, room, media = _watch_room(tmp_path, monkeypatch, viewer, helper=None)
    engine.run(room, Run(id="r", room_id="lab"), "what is in this clip?")
    system_and_chat = json.dumps(calls[0])
    assert "posted a video clip" in system_and_chat and media in system_and_chat and "watch_video" in system_and_chat


# --- the composer: paste, thumbnails, the x ---------------------------------------------------------------------------

def test_clipboard_media_reads_a_picture_files_and_a_file_url(qtbot, tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtGui import QImage

    from waerhouse.ui import clipboard_media as cm

    image = QImage(32, 24, QImage.Format.Format_RGB32)
    image.fill(0xFF0000)
    mime = QMimeData()
    mime.setImageData(image)
    assert cm.wants(mime)
    items, problems = cm.from_mime(mime)
    assert problems == [] and len(items) == 1 and items[0]["mime"] == "image/png" and items[0]["raw"].startswith(b"\x89PNG")

    pic, clip, other = tmp_path / "a.png", tmp_path / "b.mp4", tmp_path / "c.exe"
    pic.write_bytes(_png())
    clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 30)
    other.write_bytes(b"MZ")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p)) for p in (pic, clip, other)])
    items, problems = cm.from_mime(mime)
    assert [i["mime"] for i in items] == ["image/png", "video/mp4"] and len(problems) == 1 and "c.exe" in problems[0]

    text = QMimeData()
    text.setText(QUrl.fromLocalFile(str(pic)).toString())                # a pasted file:// URL
    assert cm.wants(text) and [i["name"] for i in cm.from_mime(text)[0]] == ["a.png"]
    fake = tmp_path / "fake.png"
    fake.write_bytes(b"MZ pretending")
    items, problems = cm.item_from_file(fake)
    assert items is None and "only pictures" in problems
    plain = QMimeData()
    plain.setText("just words")
    assert not cm.wants(plain)


def test_ctrl_v_adds_thumbnails_the_x_removes_one_and_send_posts_the_rest(qtbot, tmp_path):
    from PySide6.QtCore import QMimeData, QUrl
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QPushButton

    from tests.test_ui import _host, _window

    host = _host(tmp_path)
    window = None
    try:
        client, window = _window(qtbot, host)
        sent = []
        client.post_message = lambda room_id, text, images=None, reply_to="", **extra: (sent.append((text, images)) or {"run_id": ""})
        window._media_ok = True
        window._room_id = "r"
        # a pasted clipboard picture
        image = QImage(40, 30, QImage.Format.Format_RGB32)
        image.fill(0x00FF00)
        mime = QMimeData()
        mime.setImageData(image)
        window.composer.insertFromMimeData(mime)
        # copied files (a picture and a clip)
        pic, clip = tmp_path / "p.png", tmp_path / "c.mp4"
        pic.write_bytes(_png("blue"))
        clip.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"0" * 30)
        files = QMimeData()
        files.setUrls([QUrl.fromLocalFile(str(pic)), QUrl.fromLocalFile(str(clip))])
        window.composer.insertFromMimeData(files)
        assert len(window._pending) == 3 and not window.attach_bar.isHidden()
        buttons = window.attach_bar.findChildren(QPushButton, "attachRemove")
        assert len(buttons) == 3
        thumbs = window.attach_bar.findChildren(type(window.attach_label), "attachThumb")
        assert len(thumbs) == 3 and thumbs[0].pixmap() is not None and not thumbs[0].pixmap().isNull()
        assert "clip" in thumbs[2].text()
        buttons[1].click()                                                 # the x on the second one
        assert [p["mime"] for p in window._pending] == ["image/png", "video/mp4"]
        assert len(window.attach_bar.findChildren(QPushButton, "attachRemove")) == 2
        window.composer.setPlainText("what do you think?")
        window._send()
        qtbot.waitUntil(lambda: bool(sent), timeout=5000)
        text, images = sent[0]
        assert text == "what do you think?" and len(images) == 2
        assert [attachments.sniff(base64.b64decode(i["b64"])) for i in images] == ["image/png", "video/mp4"]
        assert window._pending == [] and window.attach_bar.isHidden()       # sending clears the bar
        # the limit, and a plain-text paste still goes into the text box
        window._add_pending([{"name": "x", "mime": "image/png", "raw": _png()}] * 9)
        assert len(window._pending) == attachments.MAX_ATTACHMENTS
        text_only = QMimeData()
        text_only.setText("pasted words")
        window.composer.insertFromMimeData(text_only)
        assert "pasted words" in window.composer.toPlainText()
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_a_minor_sees_no_attachments_added(qtbot, tmp_path):
    from tests.test_ui import _host, _window

    host = _host(tmp_path, adult=False)
    window = None
    try:
        _client, window = _window(qtbot, host)
        window._media_ok = False
        window._add_pending([{"name": "x", "mime": "image/png", "raw": _png()}])
        assert window._pending == [] and window.attach_bar.isHidden()
    finally:
        host.stop()
        if window is not None:
            window.close()
