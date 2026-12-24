"""Reply-target indicators: the chip on a sent bubble and the bar above the composer. Mocks only, no GPU."""

from __future__ import annotations

import io

from PySide6.QtGui import QPixmap

from tests.test_ui import _host, _window
from waerhouse.ui.main_window import Bubble, reply_chip_text


def _png(color="red", size=(64, 48)) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, "PNG")
    return buf.getvalue()


def _sent(**extra) -> dict:
    row = {"id": "u1", "room_id": "r", "role": "user", "speaker_id": "user", "speaker_name": "You", "text": "make it night",
           "reply_to": "a1", "reply_media_id": "m1", "reply_media_kind": "image", "reply_media_message_id": "x1",
           "reply_media_by": "Ada"}
    row.update(extra)
    return row


def test_chip_words():
    assert reply_chip_text("Ada", "image", False) == "Replying to Ada's picture"
    assert reply_chip_text("Ada", "video", False) == "Replying to Ada's clip"
    assert reply_chip_text("", "video", False) == "Replying to a clip"
    assert reply_chip_text("Ada", "image", True) == "Replying to a picture that was deleted"
    assert reply_chip_text("Gork", "chat") == "Replying to Gork"
    assert reply_chip_text("Gork", "", preview="try softer lighting") == "Replying to Gork: try softer lighting"
    assert reply_chip_text("", "chat", True) == "Replying to a message that was deleted"
    assert reply_chip_text("", "chat") == "Replying to a message"


def test_sent_bubble_shows_the_chip_and_a_click_goes_to_the_target(qtbot):
    went = []
    bubble = Bubble(_sent(), on_goto=went.append)
    qtbot.addWidget(bubble)
    assert bubble.quote is not None and bubble.quote.label.text() == "Replying to Ada's picture"
    pix = QPixmap()
    assert pix.loadFromData(_png())
    bubble.quote.set_thumb(pix)
    assert not bubble.quote.thumb.isHidden()
    bubble.quote.clicked.emit()
    assert went == ["x1"]


def test_plain_bubbles_have_no_chip(qtbot):
    bubble = Bubble({"id": "u2", "role": "user", "speaker_id": "user", "speaker_name": "You", "text": "hi"})
    qtbot.addWidget(bubble)
    assert bubble.quote is None


def test_text_reply_bubble_shows_the_chip_and_a_click_goes_to_the_target(qtbot):
    went = []
    bubble = Bubble(
        {"id": "u3", "role": "user", "speaker_id": "user", "speaker_name": "You", "text": "yeah do this one",
         "reply_to": "a1", "reply_to_name": "Gork", "reply_message_id": "m9",
         "reply_preview": "try softer lighting"},
        on_goto=went.append,
    )
    qtbot.addWidget(bubble)
    assert bubble.quote is not None and bubble.quote.label.text() == "Replying to Gork: try softer lighting"
    bubble.quote.clicked.emit()
    assert went == ["m9"]


def test_a_deleted_target_shows_as_deleted_and_does_not_navigate(qtbot):
    went = []
    stored = Bubble(_sent(reply_media_id="", reply_media_deleted=True), on_goto=went.append)
    qtbot.addWidget(stored)
    assert stored.quote.label.text() == "Replying to a picture that was deleted" and stored.quote.deleted
    pix = QPixmap()
    assert pix.loadFromData(_png())
    stored.quote.set_thumb(pix)
    assert stored.quote.thumb.isHidden()  # nothing to show for a deleted target
    live = Bubble(_sent(), on_goto=went.append)
    qtbot.addWidget(live)
    live.quote_deleted()
    assert live.quote.deleted and live.message["reply_media_deleted"] and not live.message["reply_media_id"]
    assert live.quote.label.text() == "Replying to a picture that was deleted"
    from PySide6.QtCore import Qt

    qtbot.mouseClick(live.quote, Qt.MouseButton.LeftButton)
    assert went == []


def test_composer_bar_shows_thumbnail_and_the_x_removes_reply_media_from_the_send(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client, window = _window(qtbot, host)
        sent = []
        client.get_media = lambda media_id: (_png(), "image/png")
        client.post_message = lambda room_id, text, images=None, reply_to="", **extra: (sent.append((text, reply_to, extra)) or {"run_id": ""})
        window._media_ok = True
        window._room_id = "r"
        target = {"speaker_id": "a1", "speaker_name": "Ada", "media_id": "m1", "media_kind": "image"}
        window.set_reply_target(target)
        qtbot.waitUntil(lambda: not window.reply_thumb.isHidden(), timeout=5000)
        assert window.reply_thumb.pixmap() is not None and not window.reply_thumb.pixmap().isNull()
        assert window.reply_media() == "m1" and "picture" in window.reply_label.text()
        # the X: the target, the thumbnail and the label go, and nothing about it is sent
        window.reply_clear.click()
        assert window.reply_media() == "" and window.reply_target() == ""
        assert window.reply_thumb.isHidden() and window.reply_label.isHidden()
        window.composer.setPlainText("hello again")
        window._send()
        qtbot.waitUntil(lambda: bool(sent), timeout=5000)
        assert sent[0][1] == "" and "reply_media_id" not in sent[0][2]
        # without clearing, the id goes with the message
        window.set_reply_target(target)
        window.composer.setPlainText("make it night")
        window._send()
        qtbot.waitUntil(lambda: len(sent) == 2, timeout=5000)
        assert sent[1][1] == "a1" and sent[1][2] == {"reply_media_id": "m1"}
        assert window.reply_media() == "" and window.reply_thumb.isHidden()  # sending clears the bar
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_deleting_the_target_drops_it_from_the_composer_and_marks_chips(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client, window = _window(qtbot, host)
        client.get_media = lambda media_id: (_png(), "image/png")
        window._media_ok = True
        window._room_id = "r"
        window._add_message(_sent())
        window.set_reply_target({"speaker_id": "a1", "speaker_name": "Ada", "media_id": "m1", "media_kind": "image"})
        assert window.reply_media() == "m1"
        window._media_deleted("m1")
        assert window.reply_media() == "" and window.reply_target() == "a1"
        assert window.reply_label.text() == "Replying to Ada" and window.reply_thumb.isHidden()
        chip = window.transcript.findChildren(Bubble)[0]
        assert chip.quote.deleted and "deleted" in chip.quote.label.text()
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_goto_scrolls_to_the_target_message_and_ignores_unknown_ones(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        _client, window = _window(qtbot, host)
        window._room_id = "r"
        for i in range(30):
            window._add_message({"id": f"m{i}", "room_id": "r", "role": "agent", "speaker_id": "a1", "speaker_name": "Ada",
                                 "text": "line " + "x" * 80 + str(i)})
        qtbot.wait(100)
        window._scroll_bottom()
        assert window._goto_message("m0") is True
        qtbot.waitUntil(lambda: window.scroll.verticalScrollBar().value() < window.scroll.verticalScrollBar().maximum(), timeout=2000)
        assert window._goto_message("nope") is False
    finally:
        host.stop()
        if window is not None:
            window.close()


def test_composer_sends_reply_message_id_for_a_text_reply(qtbot, tmp_path):
    host = _host(tmp_path)
    window = None
    try:
        client, window = _window(qtbot, host)
        sent = []
        client.post_message = lambda room_id, text, images=None, reply_to="", **extra: (
            sent.append((text, reply_to, extra)) or {"run_id": ""}
        )
        window._room_id = "r"
        window.set_reply_target({"id": "t1", "speaker_id": "a1", "speaker_name": "Gork", "text": "try softer lighting"})
        assert window.reply_target() == "a1" and "Gork" in window.reply_label.text()
        window.composer.setPlainText("yeah do this one")
        window._send()
        qtbot.waitUntil(lambda: bool(sent), timeout=5000)
        assert sent[0][1] == "a1" and sent[0][2] == {"reply_message_id": "t1"}
        assert window.reply_target() == ""  # sending clears the bar
    finally:
        host.stop()
        if window is not None:
            window.close()

