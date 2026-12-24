"""Videos play inline in the bubble (poster, click to play/pause, loop, muted); Open and Show in folder; no GPU."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QPushButton

from waerhouse.ui import video_embed as ve
from waerhouse.ui.main_window import Bubble

MP4_HEAD = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"


def _real_mp4(tmp_path, w=64, h=48):
    from waerhouse.safety.frames import find_ffmpeg

    exe = find_ffmpeg()
    if not exe:
        pytest.skip("no ffmpeg")
    out = tmp_path / "clip.mp4"
    proc = subprocess.run(
        [exe, "-y", "-f", "lavfi", "-i", f"testsrc=size={w}x{h}:rate=8:duration=1", "-pix_fmt", "yuv420p", str(out)],
        capture_output=True,
    )
    assert proc.returncode == 0
    return out.read_bytes()


class FakeSink(QObject):
    videoFrameChanged = Signal(object)


class FakeAudio(QObject):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.muted = None
        self.volume = None

    def setMuted(self, value):
        self.muted = value

    def setVolume(self, value):
        self.volume = value


class FakePlayer(QObject):
    errorOccurred = Signal(object, str)

    class Loops:
        Infinite = -1

    instances = []

    def __init__(self, parent=None):
        super().__init__(parent)
        self.calls = []
        self.source = None
        self.loops = None
        self.audio = None
        FakePlayer.instances.append(self)

    def setAudioOutput(self, audio):
        self.audio = audio

    def setVideoSink(self, sink):
        self.sink = sink

    def setLoops(self, value):
        self.loops = value

    def setSource(self, url):
        self.source = url.toLocalFile()

    def play(self):
        self.calls.append("play")

    def pause(self):
        self.calls.append("pause")

    def stop(self):
        self.calls.append("stop")


@pytest.fixture
def fake_mm():
    FakePlayer.instances = []
    from types import SimpleNamespace

    return SimpleNamespace(QMediaPlayer=FakePlayer, QAudioOutput=FakeAudio, QVideoSink=FakeSink)


def test_media_without_an_extension_is_saved_as_a_playable_mp4(tmp_path):
    data = MP4_HEAD + b"x" * 100
    path = ve.playable_file("4c8f9d460e6a", data, "video/mp4", tmp_path)
    assert path.name == "4c8f9d460e6a.mp4" and path.read_bytes() == data
    assert ve.playable_file("4c8f9d460e6a", data, "video/mp4", tmp_path) == path  # reused
    assert ve.playable_file("x1", data, "application/octet-stream", tmp_path).suffix == ".mp4"  # sniffed
    assert ve.playable_file("x2", b"\x1a\x45\xdf\xa3zz", "", tmp_path).suffix == ".webm"
    assert ve.playable_file("../evil", data, "video/mp4", tmp_path).parent == tmp_path  # no path escape
    assert not list(tmp_path.glob("*.part"))


def test_is_video_uses_the_mime_then_the_bytes():
    assert ve.is_video(b"", "video/mp4") and ve.is_video(MP4_HEAD, "application/octet-stream")
    assert not ve.is_video(MP4_HEAD, "image/png") and not ve.is_video(b"\x89PNG", "application/octet-stream")


def test_video_bubble_shows_a_poster_and_plays_and_pauses_on_click(qtbot, tmp_path, fake_mm):
    data = _real_mp4(tmp_path)
    path = ve.playable_file("m1", data, "video/mp4", tmp_path)
    poster = ve.poster_png(path)
    assert poster[:4] == b"\x89PNG"
    bubble = Bubble({"id": "x", "role": "agent", "speaker_id": "a", "speaker_name": "A", "text": "Made a file.",
                     "media_id": "m1"})
    qtbot.addWidget(bubble)
    bubble.set_video(path, poster, multimedia=fake_mm)
    video = bubble.video
    assert video is not None and not bubble.media.isVisible()
    assert video.surface.width() == ve.EMBED_WIDTH  # same width as image embeds
    assert video.surface.pixmap() is not None and not video.surface.pixmap().isNull()
    assert FakePlayer.instances == []  # no decoder until the reader clicks
    qtbot.mouseClick(video.surface, Qt.MouseButton.LeftButton)
    player = FakePlayer.instances[0]
    assert player.calls == ["play"] and video.playing
    assert player.loops == FakePlayer.Loops.Infinite  # loops
    assert player.audio.muted is True and player.audio.volume == 0.0  # muted by default
    assert Path(player.source) == path
    qtbot.mouseClick(video.surface, Qt.MouseButton.LeftButton)
    assert player.calls == ["play", "pause"] and not video.playing
    qtbot.mouseClick(video.surface, Qt.MouseButton.LeftButton)
    assert player.calls[-1] == "play" and len(FakePlayer.instances) == 1


def test_frames_from_the_player_replace_the_poster(qtbot, tmp_path, fake_mm):
    from PySide6.QtGui import QColor, QImage

    path = ve.playable_file("m2", MP4_HEAD, "video/mp4", tmp_path)
    video = ve.VideoEmbed(path, b"", multimedia=fake_mm)
    qtbot.addWidget(video)
    video.toggle()
    image = QImage(560, 320, QImage.Format.Format_RGB32)
    image.fill(QColor("red"))
    class Frame:
        def toImage(self):
            return image

    FakePlayer.instances[0].sink.videoFrameChanged.emit(Frame())
    assert video.surface.width() == ve.EMBED_WIDTH and video.surface.height() == 160  # keeps the aspect ratio


def test_a_portrait_clip_is_scaled_to_fit_not_stretched(qtbot, tmp_path, fake_mm):
    from PySide6.QtGui import QColor, QImage

    path = ve.playable_file("m6", MP4_HEAD, "video/mp4", tmp_path)
    video = ve.VideoEmbed(path, b"", multimedia=fake_mm)
    qtbot.addWidget(video)
    image = QImage(480, 832, QImage.Format.Format_RGB32)  # what Wan made for the first clip
    image.fill(QColor("blue"))
    buf = __import__("PySide6.QtCore", fromlist=["QBuffer"])
    from PySide6.QtCore import QBuffer, QIODevice

    qb = QBuffer()
    qb.open(QIODevice.OpenModeFlag.WriteOnly)
    image.save(qb, "PNG")
    video.set_poster(bytes(qb.data()))
    assert video.surface.height() == ve.EMBED_MAX_HEIGHT and video.surface.width() <= ve.EMBED_WIDTH
    del buf


def test_open_and_show_in_folder_buttons(qtbot, tmp_path, fake_mm):
    path = ve.playable_file("m3", MP4_HEAD, "video/mp4", tmp_path)
    opened, shown = [], []
    video = ve.VideoEmbed(path, b"", multimedia=fake_mm, on_open=opened.append, on_reveal=shown.append)
    qtbot.addWidget(video)
    qtbot.mouseClick(video.findChild(QPushButton, "videoOpen"), Qt.MouseButton.LeftButton)
    qtbot.mouseClick(video.findChild(QPushButton, "videoFolder"), Qt.MouseButton.LeftButton)
    assert opened == [path] and shown == [path]


def test_without_qt_multimedia_there_is_a_poster_open_button_and_a_click_opens_the_file(qtbot, tmp_path):
    data = _real_mp4(tmp_path)
    path = ve.playable_file("m4", data, "video/mp4", tmp_path)
    opened = []
    video = ve.VideoEmbed(path, ve.poster_png(path), multimedia=None, on_open=opened.append)
    qtbot.addWidget(video)
    assert not video.inline_available and not video.surface.pixmap().isNull()
    assert video.findChild(QPushButton, "videoOpen") is not None
    qtbot.mouseClick(video.surface, Qt.MouseButton.LeftButton)
    assert opened == [path]


def test_a_player_error_falls_back_to_open(qtbot, tmp_path, fake_mm):
    path = ve.playable_file("m5", MP4_HEAD, "video/mp4", tmp_path)
    opened = []
    video = ve.VideoEmbed(path, b"", multimedia=fake_mm, on_open=opened.append)
    qtbot.addWidget(video)
    video.toggle()
    FakePlayer.instances[0].errorOccurred.emit(1, "no codec")
    assert not video.playing and not video.inline_available and "Open" in video.hint.text()


def test_reveal_commands_per_platform():
    calls = []
    run = lambda cmd: calls.append(cmd)  # noqa: E731
    assert ve.reveal_in_folder(r"C:\a b\c.mp4", run, "win32")
    assert ve.reveal_in_folder("/x/y.mp4", run, "darwin")
    assert ve.reveal_in_folder("/x/y.mp4", run, "linux")
    assert calls == [["explorer", r"/select,C:\a b\c.mp4"], ["open", "-R", "/x/y.mp4"], ["xdg-open", str(Path("/x/y.mp4").parent)]]

    def boom(cmd):
        raise OSError

    assert ve.reveal_in_folder("/x", boom, "linux") is False


def test_the_real_qt_multimedia_classes_import_here_or_the_fallback_is_used():
    mm = ve.load_multimedia()
    assert mm is None or all(hasattr(mm, n) for n in ("QMediaPlayer", "QAudioOutput", "QVideoSink"))


def test_set_thumb_with_video_bytes_embeds_a_player_from_history(qtbot, tmp_path, monkeypatch):
    """History messages come through the same path: bytes + mime, extension-less storage."""
    monkeypatch.setattr(ve, "cache_dir", lambda: tmp_path)
    data = _real_mp4(tmp_path)
    bubble = Bubble({"id": "h1", "role": "agent", "speaker_id": "a", "speaker_name": "A", "text": "Made a file.",
                     "media_id": "4c8f9d460e6a"})
    qtbot.addWidget(bubble)
    bubble.set_thumb(data, "video/mp4")
    assert bubble.video is not None and bubble.video.path.name == "4c8f9d460e6a.mp4"
    # and an image still uses the thumbnail label
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "blue").save(buf, "PNG")
    img = Bubble({"id": "h2", "role": "agent", "speaker_id": "a", "speaker_name": "A", "text": "i", "media_id": "z"})
    qtbot.addWidget(img)
    img.set_thumb(buf.getvalue(), "image/png")
    assert img.video is None and img.media.pixmap() is not None


def test_window_loads_a_stored_video_message_as_an_inline_player(qtbot, tmp_path, monkeypatch):
    """A video message in history (extension-less media file + .json) renders as a player in the real window."""
    from datetime import date

    from tests.test_ui import _host
    from waerhouse.client import HostClient
    from waerhouse.ui.main_window import MainWindow

    monkeypatch.setattr(ve, "cache_dir", lambda: tmp_path / "cache")
    host = _host(tmp_path / "home")
    window = None
    try:
        data = _real_mp4(tmp_path)
        media_id = host.store.save_media(data, "video/mp4")
        raw = host.store.home / "media"
        assert (raw / media_id).is_file() and not list(raw.glob(f"{media_id}.mp4"))
        meta = json.loads((raw / f"{media_id}.json").read_text())
        assert meta["mime"] == "video/mp4"
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", provider_id="xai", model="grok-4")
        room = client.create_room("Lab", [agent["id"]])
        host.store.append_message({"id": "vm1", "room_id": room["id"], "role": "agent", "speaker_id": agent["id"], "speaker_name": "Ada",
                                            "text": "Made a file.", "media_id": media_id, "kind": "chat"})
        window = MainWindow(client)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitUntil(lambda: window.room_list.count() == 1, timeout=5000)
        window.room_list.setCurrentRow(0)
        qtbot.waitUntil(lambda: any(getattr(b, "video", None) is not None
                                    for b in window.transcript.findChildren(Bubble)), timeout=8000)
        bubble = next(b for b in window.transcript.findChildren(Bubble) if getattr(b, "video", None) is not None)
        assert bubble.video.path.name == f"{media_id}.mp4" and bubble.video.path.read_bytes() == data
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_many_threads_asking_for_the_same_clip_write_it_once_and_none_fail(tmp_path):
    import threading

    data = MP4_HEAD + b"x" * 5000
    results, errors = [], []

    def ask():
        try:
            results.append(ve.playable_file("1e492f72cf7c", data, "video/mp4", tmp_path))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=ask) for _ in range(12)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and len(set(results)) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1e492f72cf7c.mp4"]  # no .part left behind


def test_part_files_have_names_of_their_own(tmp_path, monkeypatch):
    seen = []
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda a, b: (seen.append(os.path.basename(a)), real(a, b))[1])
    ve.playable_file("m9", MP4_HEAD, "video/mp4", tmp_path)
    ve.playable_file("m9", MP4_HEAD + b"1", "video/mp4", tmp_path)  # different size: written again
    assert len(seen) == 2 and len(set(seen)) == 2 and all(n.endswith(".part") and n != "m9.mp4.part" for n in seen)


def test_a_rename_that_is_refused_for_a_moment_is_retried(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def flaky(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(32, "The process cannot access the file because it is being used by another process")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    monkeypatch.setattr(ve.time, "sleep", lambda s: None)
    path = ve.playable_file("m8", MP4_HEAD, "video/mp4", tmp_path)
    assert path.name == "m8.mp4" and path.read_bytes() == MP4_HEAD and len(calls) == 3


def test_a_file_that_stays_open_falls_back_to_a_second_name_and_logs_it(tmp_path, monkeypatch):
    real, logged = os.replace, []

    def locked(a, b):
        if os.path.basename(b) == "m7.mp4":
            raise PermissionError(32, "in use")
        return real(a, b)

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(ve.time, "sleep", lambda s: None)
    monkeypatch.setattr(ve, "_log", lambda what, exc: logged.append((what, str(exc))))
    (tmp_path / "m7.mp4").write_bytes(b"old and open")  # the target exists with another size, held open by a player
    path = ve.playable_file("m7", MP4_HEAD, "video/mp4", tmp_path)  # no exception
    assert path.read_bytes() == MP4_HEAD and path.name != "m7.mp4" and path.name.startswith("m7-")
    assert logged and "rename" in logged[0][0]
    assert not list(tmp_path.glob("*.part"))


def test_an_existing_file_of_the_right_size_is_never_touched(tmp_path, monkeypatch):
    (tmp_path / "m6.mp4").write_bytes(MP4_HEAD)
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(AssertionError("must not rename")))
    assert ve.playable_file("m6", MP4_HEAD, "video/mp4", tmp_path).name == "m6.mp4"
