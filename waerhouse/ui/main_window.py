"""Main window. Rooms, agents, the transcript, and the room rail.

Every host call goes through waerhouse.client.HostClient.
"""

from __future__ import annotations

import base64
import threading

from PySide6.QtCore import QEvent, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStyle,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from waerhouse.rooms import activity_icon
from waerhouse.ui import media_actions as actions
from waerhouse.ui.layout_fit import ElidedLabel
from waerhouse.ui.dialogs import AgentEditor, AgentForm, ProvidersDialog, SettingsDialog, ToolHistoryDialog
from waerhouse.ui.badges import circle_pixmap
from waerhouse.ui.theme import ACCENT, SUCCESS_BORDER, TEXT_DIM
from waerhouse.ui.onboarding import OnboardingDialog
from waerhouse.ui.workers import CallThread, EventThread


def _queue_line(prefix: str, item: dict) -> str:
    agent = (item or {}).get("agent") or "local"
    model = (item or {}).get("model") or ""
    step = (item or {}).get("step") or ""
    phase = (item or {}).get("phase") or ""
    line = f"{prefix}: {agent} · {model} · {step}"
    return f"{line} — {phase}" if phase else line


class Composer(QPlainTextEdit):
    media_pasted = Signal(object, object)  # object, not list (PySide6 would copy-convert); (items, problems): Ctrl+V of a picture, clip files or a file URL

    def canInsertFromMimeData(self, source) -> bool:
        from waerhouse.ui import clipboard_media

        return clipboard_media.wants(source) or super().canInsertFromMimeData(source)

    def insertFromMimeData(self, source) -> None:
        from waerhouse.ui import clipboard_media

        if clipboard_media.wants(source):
            items, problems = clipboard_media.from_mime(source)
            self.media_pasted.emit(items, problems)
            return
        super().insertFromMimeData(source)

    def __init__(self, on_send, parent=None):
        super().__init__(parent)
        self._on_send = on_send
        self.setObjectName("composer")
        self.setPlaceholderText("Message the room. Enter sends, Shift+Enter adds a line. @ mentions a member.")
        self.setFixedHeight(self.fontMetrics().lineSpacing() * 4 + 12)
        self._names: list[str] = []
        self.popup = QListWidget(self)
        self.popup.setWindowFlags(Qt.WindowType.Popup)
        self.popup.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.popup.itemClicked.connect(self._accept_mention)
        self.textChanged.connect(self._maybe_popup)

    def set_names(self, names: list[str]) -> None:
        self._names = list(names)

    def keyPressEvent(self, event) -> None:
        if self.popup.isVisible() and event.key() in {
            Qt.Key.Key_Up, Qt.Key.Key_Down, Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Escape, Qt.Key.Key_Tab,
        }:
            if event.key() == Qt.Key.Key_Escape:
                self.popup.hide()
                return
            if event.key() == Qt.Key.Key_Up:
                row = max(0, self.popup.currentRow() - 1)
                self.popup.setCurrentRow(row)
                return
            if event.key() == Qt.Key.Key_Down:
                row = min(self.popup.count() - 1, self.popup.currentRow() + 1)
                self.popup.setCurrentRow(row)
                return
            self._accept_mention(self.popup.currentItem())
            return
        shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and not shift:
            self._on_send()
            return
        super().keyPressEvent(event)

    def _token(self) -> str | None:
        text = self.toPlainText()
        cursor = self.textCursor().position()
        chunk = text[:cursor]
        at = chunk.rfind("@")
        if at < 0:
            return None
        if at > 0 and chunk[at - 1] not in " \n\t":
            return None
        word = chunk[at + 1:]
        if any(ch in word for ch in " \n\t"):
            return None
        return word

    def _maybe_popup(self) -> None:
        word = self._token()
        if word is None:
            self.popup.hide()
            return
        low = word.lower()
        matches = [name for name in self._names if name.lower().startswith(low)]
        matches.append("all")
        matches = [name for name in matches if name.lower().startswith(low)]
        if not matches:
            self.popup.hide()
            return
        self.popup.clear()
        for name in matches:
            self.popup.addItem("@" + name)
        self.popup.setCurrentRow(0)
        point = self.mapToGlobal(self.cursorRect().topLeft())
        self.popup.move(point.x(), point.y() - min(160, 24 * len(matches)) - 4)
        self.popup.resize(180, min(160, 24 * len(matches) + 4))
        self.popup.show()

    def _accept_mention(self, item) -> None:
        if item is None:
            self.popup.hide()
            return
        text = self.toPlainText()
        cursor = self.textCursor()
        pos = cursor.position()
        chunk = text[:pos]
        at = chunk.rfind("@")
        if at < 0:
            self.popup.hide()
            return
        cursor.setPosition(at)
        cursor.setPosition(pos, cursor.MoveMode.KeepAnchor)
        cursor.insertText(item.text() + " ")
        self.popup.hide()
        self.setFocus()




def _hard_breaks(src: str) -> str:
    """Keep single line breaks inside a paragraph (chat text is written line by line)."""
    out = []
    fenced = False
    lines = src.split("\n")
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("\x60\x60\x60", "~~~")):
            fenced = not fenced
            out.append(line)
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if not fenced and line.strip() and nxt.strip() and not line.endswith("  "):
            out.append(line + "  ")
        else:
            out.append(line)
    return "\n".join(out)


def markdown_to_html(text: str) -> str:
    """Chat message Markdown (bold, italics, lists, code, links) as safe rich text. Raw HTML is shown as text."""
    src = str(text or "")
    if not src.strip():
        return ""
    try:
        from PySide6.QtGui import QTextDocument

        doc = QTextDocument()
        features = (QTextDocument.MarkdownFeature.MarkdownDialectGitHub
                    | QTextDocument.MarkdownFeature.MarkdownNoHTML)
        doc.setMarkdown(_hard_breaks(src), features)
        html = doc.toHtml()
        start = html.find("<body")
        start = html.find(">", start) + 1 if start >= 0 else 0
        end = html.rfind("</body>")
        body = html[start:end if end > 0 else len(html)].strip()
        body = body.replace("font-family:'monospace'", "font-family:'Consolas','DejaVu Sans Mono',monospace")
        body = body.replace('color:#0000ff;', 'color:#a99ff7;')
        return body or html_escape(src)
    except Exception:
        return html_escape(src).replace("\n", "<br>")


def html_escape(text: str) -> str:
    import html as _html

    return _html.escape(str(text or ""), quote=False)


def tool_line_html(text: str) -> str:
    """'*Bram* used *search*!' -> escaped HTML with the starred names in bold."""
    import html
    import re

    return re.sub(r"\*([^*\n]{1,64})\*", r"<b>\1</b>", html.escape(str(text or ""), quote=False))


THUMB_PX = 40
ROOM_RAIL_WIDTH = 260  # the room rail's width when it opens (the splitter's third pane)
ROOM_RAIL_KEY = "roomRailOpen"  # QSettings key; open unless the user closed it
ROOM_EVAL_ROLE = Qt.ItemDataRole.UserRole + 7  # True on a chat-list row that is an evaluation chat (the beaker)


def reply_chip_text(who: str, kind: str = "", deleted: bool = False, preview: str = "") -> str:
    """The words on a "Replying to" chip: a text message, or whose picture or clip, or that it is gone."""
    if kind not in {"image", "video"}:
        if deleted:
            return "Replying to a message that was deleted"
        clip = " ".join(str(preview or "").split())
        if len(clip) > 80:
            clip = clip[:77] + "..."
        if who and clip:
            return f"Replying to {who}: {clip}"
        if who:
            return f"Replying to {who}"
        if clip:
            return f"Replying to: {clip}"
        return "Replying to a message"
    noun = "clip" if kind == "video" else "picture"
    if deleted:
        return f"Replying to a {noun} that was deleted"
    return f"Replying to {who}'s {noun}" if who else f"Replying to a {noun}"


def _fit_pixmap(pix: QPixmap) -> QPixmap:
    return pix.scaled(THUMB_PX, THUMB_PX, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)


class ReplyQuote(QFrame):
    """The small "Replying to" strip at the top of a sent bubble: thumbnail or label; a click goes to the target."""

    clicked = Signal()

    def __init__(self, text: str, deleted: bool = False):
        super().__init__()
        self.setObjectName("replyQuote")
        self.deleted = deleted
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 4, 8, 4)
        row.setSpacing(8)
        self.thumb = QLabel("")
        self.thumb.setObjectName("replyThumb")
        self.thumb.setFixedSize(THUMB_PX, THUMB_PX)
        self.thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb.setVisible(False)
        self.label = QLabel(text)
        self.label.setObjectName("replyQuoteText")
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        row.addWidget(self.thumb)
        row.addWidget(self.label, 1)
        self.set_deleted(deleted)

    def set_thumb(self, pix: QPixmap) -> None:
        if self.deleted or pix is None or pix.isNull():
            return
        self.thumb.setPixmap(_fit_pixmap(pix))
        self.thumb.setVisible(True)

    def set_deleted(self, deleted: bool, text: str = "") -> None:
        self.deleted = bool(deleted)
        if deleted:
            self.thumb.clear()
            self.thumb.setVisible(False)
            if text:
                self.label.setText(text)
            self.label.setStyleSheet(f"color: {TEXT_DIM}; font-style: italic;")
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.setToolTip("")
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            self.setToolTip("Go to that message")

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.deleted:
            self.clicked.emit()
        super().mousePressEvent(event)


class Bubble(QFrame):
    def __init__(self, message: dict, on_reply=None, on_media=None, on_goto=None, on_stop=None):
        super().__init__()
        self.message = dict(message or {})
        self._on_reply = on_reply
        self._on_media = on_media
        self._on_goto = on_goto
        self._on_stop = on_stop
        self.quote = None
        self.media_kind = ""  # "image" or "video" once the media has loaded
        kind = message.get("kind") or "chat"
        self.setObjectName("ToolLine" if kind == "tool" else "Bubble")
        self.message_id = message.get("id") or ""
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        bar = QFrame()
        bar.setFixedWidth(2)
        color = message.get("color") or ACCENT
        bar.setStyleSheet(f"background-color: {color}; border: none; border-radius: 0px;")
        row.addWidget(bar)
        body = QVBoxLayout()
        body.setContentsMargins(10, 8, 10, 8)
        body.setSpacing(2)
        header = QHBoxLayout()
        chip = QLabel("")
        chip.setObjectName("speakerAvatar")
        chip.setFixedSize(20, 20)
        chip.setPixmap(circle_pixmap(
            20, color, (str(message.get("speaker_name") or "?")[:1]).upper(),
        ))
        chip.setStyleSheet("background: transparent; border: none;")
        self.chip = chip
        name = QLabel(message.get("speaker_name") or "")
        if message.get("speaker_deleted"):
            name.setObjectName("deletedSpeaker")
            name.setStyleSheet(f"color: {TEXT_DIM};")
        else:
            name.setObjectName("Muted" if kind == "tool" else "bubbleName")
        self.speaker_id = str(message.get("speaker_id") or "")
        self.activity_icon = QLabel("")
        self.activity_icon.setObjectName("activityIcon")
        self.activity_icon.setFixedWidth(18)
        self.activity_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.activity_icon.setVisible(False)
        header.addWidget(self.chip)
        header.addWidget(name)
        header.addWidget(self.activity_icon)
        header.addStretch(1)
        body.addLayout(header)
        if message.get("reply_media_id") or message.get("reply_media_deleted"):
            deleted = bool(message.get("reply_media_deleted"))
            kind_of = str(message.get("reply_media_kind") or "")
            self.quote = ReplyQuote(
                reply_chip_text(str(message.get("reply_media_by") or ""), kind_of, deleted), deleted=deleted)
            self.quote.clicked.connect(self._goto_target)
            body.addWidget(self.quote)
        elif message.get("reply_to") or message.get("reply_message_id") or message.get("reply_message_deleted"):
            deleted = bool(message.get("reply_message_deleted"))
            self.quote = ReplyQuote(
                reply_chip_text(
                    str(message.get("reply_to_name") or ""),
                    "chat",
                    deleted,
                    preview=str(message.get("reply_preview") or ""),
                ),
                deleted=deleted,
            )
            self.quote.clicked.connect(self._goto_target)
            body.addWidget(self.quote)
        raw_text = message.get("text") or ""
        if message.get("role") == "agent" and "[[DONE]]" in raw_text:
            raw_text = raw_text.replace("[[DONE]]", "").rstrip()  # a delegation Worker's done marker: not shown
        if kind == "tool":
            text = QLabel(tool_line_html(raw_text))
            text.setTextFormat(Qt.TextFormat.RichText)
        else:
            text = QLabel(markdown_to_html(raw_text))
            text.setTextFormat(Qt.TextFormat.RichText)
            text.setOpenExternalLinks(False)
        text.setObjectName("toolLine" if kind == "tool" else "bubbleText")
        text.setWordWrap(True)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        if kind == "tool":
            text.setStyleSheet("color: #85869A;")
        body.addWidget(text)
        self.text_label = text
        self.media = QLabel("")
        self.media.setObjectName("mediaThumb")
        self.media.setVisible(False)
        body.addWidget(self.media)
        self.body = body
        self.video = None
        self.deleted_label = QLabel("Media deleted")
        self.deleted_label.setObjectName("mediaDeleted")
        self.deleted_label.setStyleSheet(f"color: {TEXT_DIM}; font-style: italic;")
        self.deleted_label.setVisible(bool(message.get("media_deleted")))
        body.addWidget(self.deleted_label)
        self._block_host = None
        self._block_open = True
        self._mount_block(message.get("brief_block"))
        row.addLayout(body, 1)

    def set_speaker_badge(self, pixmap: QPixmap) -> None:
        if pixmap is None or pixmap.isNull():
            return
        self.chip.setPixmap(pixmap)

    def add_rating(self, on_rate) -> None:
        """Thumbs up / down on a Worker reply. Only evaluation chats call this."""
        if getattr(self, "thumb_up", None) is not None:
            return
        row = QHBoxLayout()
        row.setContentsMargins(0, 4, 0, 0)
        row.setSpacing(4)
        self.verdict_label = QLabel("")
        self.verdict_label.setObjectName("evalVerdict")
        self.verdict_label.setStyleSheet(f"color: {TEXT_DIM};")
        self.thumb_up = QPushButton("\U0001F44D")
        self.thumb_up.setObjectName("thumbUp")
        self.thumb_up.setToolTip("Good reply: goes to the training data (overrides the evaluator)")
        self.thumb_down = QPushButton("\U0001F44E")
        self.thumb_down.setObjectName("thumbDown")
        self.thumb_down.setToolTip("Bad reply: goes to the rejected file (overrides the evaluator)")
        for button, value in ((self.thumb_up, "up"), (self.thumb_down, "down")):
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setFixedSize(30, 24)
            button.clicked.connect(lambda checked=False, v=value: on_rate(self, v if checked else ""))
            row.addWidget(button)
        row.addWidget(self.verdict_label)
        row.addStretch(1)
        self.body.addLayout(row)
        self.set_rating(str(self.message.get("rating") or ""), str(self.message.get("eval_verdict") or ""))

    def set_rating(self, rating: str, verdict: str | None = None) -> None:
        if getattr(self, "thumb_up", None) is None:
            return
        self.message["rating"] = rating
        self.thumb_up.setChecked(rating == "up")
        self.thumb_down.setChecked(rating == "down")
        if verdict is not None:
            self.message["eval_verdict"] = verdict
        shown = str(self.message.get("eval_verdict") or "")
        self.verdict_label.setText(f"Evaluator: {shown}" if shown else "")

    def apply_brief_block(self, block) -> None:
        self.message["brief_block"] = block if isinstance(block, dict) else {}
        self._mount_block(self.message.get("brief_block"))

    def _mount_block(self, block) -> None:
        """The brief the Delegator filled in: read-only, collapsible, with Stop while the run is going."""
        host = getattr(self, "_block_host", None)
        if host is not None:
            host.setParent(None)
            host.deleteLater()
            self._block_host = None
        if not isinstance(block, dict) or not block.get("state"):
            return
        from waerhouse import delegation

        state = str(block.get("state") or "")
        host = QFrame()
        host.setObjectName("briefBlock")
        self._block_host = host
        layout = QVBoxLayout(host)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(4)
        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        toggle = QPushButton("")
        toggle.setObjectName("briefToggle")
        toggle.setFlat(True)
        toggle.setAutoDefault(False)
        toggle.setCheckable(True)
        toggle.setChecked(self._block_open)
        status = {"running": "Running", "finished": "Finished", "stopped": "Stopped"}.get(state, state.title())
        rounds = int(block.get("max_rounds") or 0)
        status_label = QLabel(f"{status}" + (f" \u00b7 up to {rounds} rounds" if rounds else ""))
        status_label.setObjectName("briefStatus")
        status_label.setStyleSheet(f"color: {TEXT_DIM};")
        head.addWidget(toggle)
        head.addWidget(status_label)
        head.addStretch(1)
        stop = None
        if state == "running":
            stop = QPushButton("Stop")
            stop.setObjectName("briefStop")
            stop.setAutoDefault(False)
            stop.setToolTip("Stop this run")
            stop.clicked.connect(lambda _checked=False: self._stop_clicked())
            head.addWidget(stop)
        layout.addLayout(head)
        body = QPlainTextEdit()
        body.setObjectName("briefBody")
        body.setReadOnly(True)
        body.setPlainText(delegation.brief_text(block.get("brief") if isinstance(block.get("brief"), dict) else {}))
        body.setFixedHeight(210)
        layout.addWidget(body)

        def shown(checked: bool) -> None:
            self._block_open = bool(checked)
            body.setVisible(bool(checked))
            toggle.setText(("\u25be " if checked else "\u25b8 ") + "Brief")

        toggle.toggled.connect(shown)
        shown(self._block_open)
        self.body.addWidget(host)

    def _stop_clicked(self) -> None:
        if callable(self._on_stop):
            self._on_stop(self)

    def set_activity(self, state: str, tip: str = "") -> None:
        glyph = activity_icon(state)
        self.activity_icon.setText(glyph)
        self.activity_icon.setToolTip(tip or "")
        self.activity_icon.setVisible(bool(glyph))

    def _goto_target(self) -> None:
        target = str(self.message.get("reply_media_message_id") or self.message.get("reply_message_id") or "")
        if target and self._on_goto is not None:
            self._on_goto(target)

    def quote_media_id(self) -> str:
        return str(self.message.get("reply_media_id") or "")

    def quote_deleted(self) -> None:
        """The picture or clip this message replied to was deleted."""
        if self.quote is None:
            return
        self.message["reply_media_id"] = ""
        self.message["reply_media_deleted"] = True
        kind_of = str(self.message.get("reply_media_kind") or "")
        self.quote.set_deleted(True, reply_chip_text("", kind_of, True))

    def flash(self) -> None:
        """A short highlight, so the eye finds the bubble the chip led to."""
        from waerhouse.ui.theme import ACCENT_SOFT

        self.setStyleSheet(f"QFrame#Bubble {{ background-color: #1A1730; border: 1px solid {ACCENT_SOFT}; }}")
        QTimer.singleShot(1400, self._unflash)

    def _unflash(self) -> None:
        try:
            self.setStyleSheet("")
        except RuntimeError:
            pass

    def can_reply(self) -> bool:
        role = self.message.get("role")
        if role == "user":
            return True
        return role in {"agent", "system"} and bool(self.message.get("speaker_id"))

    def menu_actions(self) -> list[str]:
        names = []
        if self.can_reply() and self._on_reply is not None:
            names.append("Reply")
        names.append("Copy")
        if self.media_kind and self._on_media is not None:
            names.append("Save a copy…")
            if self.media_kind == "image":
                names.append("Copy image")
            names.append("Delete media")
        return names

    def trigger(self, name: str) -> None:
        if name == "Reply" and self.can_reply() and self._on_reply is not None:
            # on a picture or clip the reply also targets that media, so the agent can edit or continue it
            self._on_reply(dict(self.message, media_kind=self.media_kind) if self.media_kind else self.message)
        elif name == "Copy":
            QApplication.clipboard().setText(self.message.get("text") or "")
        elif name in {"Save a copy…", "Copy image", "Delete media"} and self._on_media is not None and self.media_kind:
            self._on_media(name, self.message)

    def show_deleted(self) -> None:
        """The media was deleted: drop the embed (and its cached playable copy) and say so."""
        video, self.video = self.video, None
        if video is not None:
            video.stop()
            path = video.path
            video.hide()
            video.deleteLater()
            from waerhouse.safety.burn import secure_delete

            secure_delete(path)
        self.media.clear()
        self.media.setVisible(False)
        self.media_kind = ""
        self.message["media_id"] = ""
        self.message["media_deleted"] = True
        self.deleted_label.setVisible(True)

    def contextMenuEvent(self, event) -> None:
        menu = QMenu(self)
        for name in self.menu_actions():
            action = menu.addAction(name)
            action.triggered.connect(lambda _checked=False, n=name: self.trigger(n))
        menu.exec(event.globalPos())

    def set_video(self, path, poster: bytes = b"", multimedia="auto") -> None:
        """An inline player for a video message (a poster until it is clicked)."""
        from waerhouse.ui.video_embed import VideoEmbed

        old = getattr(self, "video", None)
        if old is not None:
            old.stop()
            old.deleteLater()
        self.video = VideoEmbed(path, poster, multimedia=multimedia)
        self.body.insertWidget(self.body.indexOf(self.deleted_label), self.video)
        self.media_kind = "video"
        self.media.setVisible(False)

    def set_thumb(self, data: bytes, mime: str) -> None:
        if not data:
            return
        from waerhouse.ui.video_embed import is_video

        if is_video(data, mime):
            # Called with bytes only: write the playable file here (the window prepares it off the UI thread).
            from waerhouse.ui.video_embed import playable_file, poster_png

            try:
                path = playable_file(self.message.get("media_id") or self.message_id or "video", data, mime)
            except OSError:
                return  # logged by the cache: the bubble stays plain instead of raising
            self.set_video(path, poster_png(path))
            return
        if not str(mime).startswith("image"):
            self.media.setText("File")
            self.media.setVisible(True)
            return
        pix = QPixmap()
        if not pix.loadFromData(data):
            return
        self.media.setPixmap(pix.scaledToWidth(280, Qt.TransformationMode.SmoothTransformation))
        self.media.setVisible(True)
        self.media_kind = "image"


class MemberSlot(QWidget):
    """One row in the right-pane member list: activity glyph, name, tool-history button."""

    def __init__(self, agent_id: str, name: str, on_history, parent=None):
        super().__init__(parent)
        self.agent_id = agent_id
        row = QHBoxLayout(self)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(6)
        self.icon = QLabel("")
        self.icon.setObjectName("activityIcon")
        self.icon.setFixedWidth(18)
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name = QLabel(name or agent_id)
        self.name.setObjectName("memberName")
        btn = QPushButton("⋯")
        btn.setObjectName("toolHistoryButton")
        btn.setToolTip("Tool history")
        btn.setFixedSize(26, 22)
        btn.clicked.connect(lambda _checked=False: on_history(agent_id, name or agent_id))
        row.addWidget(self.icon)
        row.addWidget(self.name, 1)
        row.addWidget(btn)

    def set_activity(self, state: str, tip: str = "") -> None:
        glyph = activity_icon(state)
        self.icon.setText(glyph)
        self.icon.setToolTip(tip or (str(state or "") if glyph else ""))


class HeroTile(QFrame):
    """The owner's agent, at the top of the Agents page. A click opens Ask Hero. The buttons keep their own clicks."""

    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("heroTile")
        self.setProperty("card", "true")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 12, 12, 12)
        row.setSpacing(12)
        stack = QWidget()
        stack.setFixedSize(56, 56)
        self.avatar = QLabel(stack)
        self.avatar.setObjectName("heroAvatar")
        self.avatar.setGeometry(0, 0, 56, 56)
        self.avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dot = QLabel(stack)
        self.dot.setObjectName("heroStatus")
        self.dot.setFixedSize(12, 12)
        self.dot.move(44, 44)
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(4)
        kicker = QLabel("HERO")
        kicker.setObjectName("PanelTitle")
        self.name = QLabel("")
        self.name.setObjectName("heroName")
        name_row = QHBoxLayout()
        name_row.setContentsMargins(0, 0, 0, 0)
        name_row.setSpacing(6)
        self.icon = QLabel("")
        self.icon.setObjectName("activityIcon")
        self.icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.icon.setVisible(False)
        name_row.addWidget(self.name)
        name_row.addWidget(self.icon)
        name_row.addStretch(1)
        self.model = QLabel("No model set")
        self.model.setObjectName("Muted")
        text.addWidget(kicker)
        text.addLayout(name_row)
        text.addWidget(self.model)
        self.dm = QPushButton("DM")
        self.dm.setObjectName("heroDm")
        self.dm.setToolTip("Ask Hero")
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setObjectName("heroSettings")
        self.settings_btn.setToolTip("Hero settings")
        for widget in (stack, self.avatar, self.dot, kicker, self.name, self.icon, self.model):
            widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row.addWidget(stack)
        row.addLayout(text, 1)
        row.addStretch(1)
        row.addWidget(self.dm)
        row.addWidget(self.settings_btn)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            child = self.childAt(event.position().toPoint())
            if not isinstance(child, QPushButton):
                self.clicked.emit()
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in {Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter}:
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)


def fit_to_screen(width: int, height: int, margin: int = 24) -> tuple[int, int]:
    """The wanted window size, cut down so it fits the screen it will open on (a restored or default size never makes the
    window wider than the monitor, whatever the display scale)."""
    try:
        screen = QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            return min(width, max(640, area.width() - margin)), min(height, max(480, area.height() - margin))
    except Exception:
        pass
    return width, height


class AvatarCache:
    """Pixmaps keyed by (agent id, avatar hash). A missing picture is fetched through the client."""

    def __init__(self, window: "MainWindow"):
        self._window = window
        self._pix: dict[tuple[str, str], QPixmap] = {}
        self._inflight: set[tuple[str, str]] = set()

    def pixmap(self, agent_id: str, avatar: str) -> QPixmap | None:
        agent_id = str(agent_id or "")
        avatar = str(avatar or "")
        if not agent_id or not avatar:
            return None
        key = (agent_id, avatar)
        found = self._pix.get(key)
        if found is not None:
            return found
        self._fetch(key)
        return None

    def _fetch(self, key: tuple[str, str]) -> None:
        if key in self._inflight:
            return
        client = self._window.client
        if not callable(getattr(client, "get_avatar", None)):
            return
        self._inflight.add(key)
        agent_id, _avatar = key

        def work():
            return client.get_avatar(agent_id)

        def done(data):
            self._inflight.discard(key)
            pix = QPixmap()
            if data:
                pix.loadFromData(bytes(data))
            if pix.isNull():
                return
            self._pix[key] = pix
            self._window._refresh_avatar_views(agent_id)

        def failed(_message: str) -> None:
            self._inflight.discard(key)

        thread = CallThread(work)
        self._window._threads.append(thread)
        thread.done.connect(done)
        thread.failed.connect(failed)
        thread.start()


class NoticeLabel(QLabel):
    """Status label that tells the window when its text changes, so the notice bar can show or hide."""

    on_text = None

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        super().setText(text)
        callback = self.on_text
        if callable(callback):
            callback(text)


class MainWindow(QMainWindow):
    def __init__(self, client):
        super().__init__()
        self.client = client
        self.setWindowTitle("Waerhouse")
        self.resize(*fit_to_screen(1200, 760))
        self._stop = threading.Event()
        self._threads: list[CallThread] = []
        self.avatars = AvatarCache(self)
        self._seen: set[str] = set()
        self._rooms: list[dict] = []
        self._agents: list[dict] = []
        self._room_id = ""
        self._typing: set[str] = set()
        self._editor: AgentEditor | None = None
        self._editors: list[AgentEditor] = []
        self._providers: ProvidersDialog | None = None
        self._settings: SettingsDialog | None = None
        self._onboarding: OnboardingDialog | None = None
        self._pending: list[dict] = []  # attachments waiting to be sent: {name, mime, raw}
        self._events: EventThread | None = None
        self._booted = False
        self._media_ok = False
        self._thumbs: dict[str, QPixmap] = {}  # media id -> small preview, for the reply chips
        self._media_browser = None
        self._choose_save = actions.choose_save_path  # replaced in tests: no dialogs
        self._ask_delete = actions.ask_delete
        self._exit_requested = False
        self._quitting = False
        self._tray = None
        self._tray_installed = False
        self._persist_ui = False
        self._close_to_tray = False
        self._tray_hint_shown = False
        self._tray_hint_done = False
        self._main_agent_id = ""
        self._main_room = None
        self._eche_agent_id = ""
        self._eche_room = None
        self._activity: dict[str, str] = {}
        self._activity_since: dict[str, float] = {}
        self._activity_extra: dict[str, str] = {}
        self._history: ToolHistoryDialog | None = None
        from waerhouse.ui.video_embed import clear_cache

        clear_cache()  # playable video copies left by an earlier run

        self.main_tabs = QTabWidget()
        self.main_tabs.setObjectName("mainTabs")
        splitter = QSplitter()
        splitter.addWidget(self._build_side())
        splitter.addWidget(self._build_chat())
        splitter.addWidget(self._build_rail())
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 720, 260])
        self._chat_splitter = splitter
        self._set_room_panel(True)  # the room rail (members, add/remove, No @mention mode) starts open
        self.chat_page = QWidget()
        self.chat_page.setObjectName("chatPage")
        chat_layout = QVBoxLayout(self.chat_page)
        chat_layout.setContentsMargins(0, 0, 0, 0)
        chat_layout.addWidget(splitter)
        self.agents_page = self._build_agents_page()
        from waerhouse.ui.eche_panel import EchePanel

        self.eche_panel = EchePanel(self)
        self.eche_page = self.eche_panel
        self.eche_page.setObjectName("echePage")
        self.models_page = self._build_models_page()
        from waerhouse.ui.lab_page import LabPage

        self.lab_page = LabPage(self)
        self.settings_page = self._build_settings_page()
        from waerhouse import extensions as _extensions
        from waerhouse.ui.extension_page import ExtensionHostPage

        self.extension_pages: dict[str, QWidget] = {}
        for _ext in _extensions.discover():
            if not _ext.has_desktop:
                continue
            try:
                _page = _ext.desktop_widget_factory(self, _ext) if _ext.desktop_widget_factory else ExtensionHostPage(_ext, self)
            except Exception:
                _page = ExtensionHostPage(_ext, self)
            self.extension_pages[_ext.id] = _page
        _init_settings = {}
        try:
            _init_settings = dict(self.client.get_settings() or {})
        except Exception:
            _init_settings = {}
        self.media_page = None
        self.main_tabs.addTab(self.chat_page, "Chat")
        self.main_tabs.addTab(self.agents_page, "Agents")
        self.main_tabs.addTab(self.eche_page, "Eche")
        self.eche_panel.sync_tab()
        self.main_tabs.addTab(self.models_page, "Models")
        self.main_tabs.addTab(self.lab_page, "Lab")
        from waerhouse.ui.resources_page import ResourcesPage

        self.resources_page = ResourcesPage(self)
        self.main_tabs.addTab(self.resources_page, "Resources")
        self.main_tabs.addTab(self.settings_page, "Settings")
        for _ext in _extensions.registry().desktop_tabs():
            _page = self.extension_pages.get(_ext.id)
            if _page is not None:
                self.main_tabs.addTab(_page, _ext.label)
        self._tab_index = self.main_tabs.currentIndex()
        self._tab_guard = False
        self._agent_nav_guard = False
        self.main_tabs.currentChanged.connect(self._on_main_tab_changed)
        ask = QPushButton("Hero")
        ask.setObjectName("askHero")
        ask.setToolTip("Ask Hero about this tab (Ctrl+0)")
        ask.setAccessibleName("Ask Hero")
        ask.setMinimumWidth(0)
        ask.setAutoDefault(False)
        ask.clicked.connect(lambda _checked=False: self.open_main_dm())
        self.main_tabs.setCornerWidget(ask, Qt.Corner.TopRightCorner)
        self.ask_hero = ask
        self._main_dm_shortcut = QShortcut(QKeySequence("Ctrl+0"), self)
        self._main_dm_shortcut.activated.connect(self._on_ask_hero_shortcut)
        from waerhouse.ui.title_bar import WindowTitleBar, install_window_chrome

        shell = QWidget()
        shell.setObjectName("windowShell")
        column = QVBoxLayout(shell)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.title_bar = WindowTitleBar(self)
        column.addWidget(self.title_bar)
        from waerhouse.ui.update_banner import UpdateBanner

        self.update_banner = UpdateBanner(self)
        self.update_banner.update_clicked.connect(self._start_app_update)
        self.update_banner.rollback_clicked.connect(self._rollback_app_update)
        self.update_banner.dismissed.connect(self._dismiss_app_update)
        column.addWidget(self.update_banner)
        from waerhouse.ui.standalone_install_ui import StandaloneMigrationBanner

        self.migration_banner = StandaloneMigrationBanner(self)
        self.migration_banner.install_clicked.connect(self._install_standalone_from_migration)
        self.migration_banner.dismissed.connect(self._dismiss_standalone_migration)
        column.addWidget(self.migration_banner)
        QTimer.singleShot(800, lambda: self._refresh_standalone_migration(_init_settings))
        self._update_timer = QTimer(self)
        self._update_timer.setInterval(60_000)
        self._update_timer.timeout.connect(self._poll_app_update)
        from waerhouse.ui.nav_rail import NavRail

        body = QWidget()
        body.setObjectName("windowBody")
        body_row = QHBoxLayout(body)
        body_row.setContentsMargins(0, 0, 0, 0)
        body_row.setSpacing(0)
        self.nav_rail = NavRail(self.main_tabs, body)
        self.main_tabs.tabBar().hide()
        # Hero moves from the (now hidden) tab corner into the side menu, so it stays reachable on every page.
        self.main_tabs.setCornerWidget(None, Qt.Corner.TopRightCorner)
        ask.setObjectName("askHero")
        ask.setParent(self.nav_rail)
        self.nav_rail.hero_slot.addWidget(ask)
        body_row.addWidget(self.nav_rail)
        body_row.addWidget(self.main_tabs, 1)
        column.addWidget(body, 1)
        self._setup_tab_drag()
        self.nav_rail.rebuild()
        self.nav_rail.status_card.clicked.connect(
            lambda: self.main_tabs.setCurrentWidget(self.resources_page))
        self.setCentralWidget(shell)
        install_window_chrome(self)
        from waerhouse.ui.eche_drawer import EcheDrawer
        from waerhouse.ui.hero_drawer import HeroDrawer

        self.hero_drawer = HeroDrawer(self)
        self.eche_drawer = EcheDrawer(self)
        self._sync_ask_hero()
        self.main_tabs.installEventFilter(self)
        self._build_status_bar()
        QTimer.singleShot(0, self._boot)
        QTimer.singleShot(0, self._load_tray_prefs)

    STATUS_EVERY_MS = 4000

    def _build_status_bar(self) -> None:
        """Always visible: what is running (llama-server, Ollama's model, GPU queue, bridge, outside processes).
        Asked from a background thread every few seconds; a slow answer is skipped, never waited for."""
        self.status_label = NoticeLabel("")
        self.status_label.setObjectName("statusProcesses")
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.statusBar().addWidget(self.status_label, 1)
        self.statusBar().setSizeGripEnabled(False)
        self.statusBar().setObjectName("noticeBar")
        self.status_label.on_text = self._sync_notice_bar
        self.statusBar().hide()
        self._status_thread: CallThread | None = None
        self._status_timer = QTimer(self)
        self._status_timer.setInterval(self.STATUS_EVERY_MS)
        self._status_timer.timeout.connect(self._poll_status)

    def _build_main_card(self) -> HeroTile:
        """The owner's agent. The old names still point at the Hero tile and its pieces."""
        card = HeroTile()
        card.clicked.connect(self.open_main_dm)
        card.dm.clicked.connect(self.open_main_dm)
        card.settings_btn.clicked.connect(self._open_main_settings)
        self.main_card = card
        self.main_card_avatar = card.avatar
        self.main_card_name = card.name
        self.main_card_icon = card.icon
        self.main_card_dm = card.dm
        self.main_card_settings = card.settings_btn
        self.main_card_model = card.model
        self.hero_dot = card.dot
        self._paint_main_card(None)
        return card

    def _paint_main_card(self, agent: dict | None) -> None:
        row = agent or {}
        name = str(row.get("name") or "")
        initial = (name[:1] or "H").upper()
        self.main_card_avatar.setPixmap(self._badge(row, 56, initial))
        self.main_card_avatar.setText("")
        self.main_card_name.setText(name)
        model = str(row.get("model") or "").strip()
        self.main_card_model.setText(model or "No model set")
        enabled = bool(row.get("id")) and bool(row.get("enabled", True))
        dot = SUCCESS_BORDER if enabled else TEXT_DIM
        self.hero_dot.setStyleSheet(f"background-color: {dot}; border: none; border-radius: 6px;")

    def _badge(self, row: dict | None, size: int, letter: str = "") -> QPixmap:
        row = row or {}
        name = str(row.get("name") or "")
        color = str(row.get("avatar_color") or row.get("color") or ACCENT)
        initial = letter or (name[:1] or "?").upper()
        source = self.avatars.pixmap(str(row.get("id") or ""), str(row.get("avatar") or ""))
        return circle_pixmap(size, color, initial, source)

    def _message_badge(self, message: dict) -> QPixmap:
        speaker = str(message.get("speaker_id") or "")
        agent = next((row for row in self._agents if str(row.get("id") or "") == speaker), None)
        if agent is not None:
            return self._badge(agent, 20)
        color = str(message.get("color") or ACCENT)
        return circle_pixmap(20, color, (str(message.get("speaker_name") or "?")[:1]).upper())

    def _refresh_avatar_views(self, agent_id: str) -> None:
        agent_id = str(agent_id or "")
        agent = next((row for row in self._agents if str(row.get("id") or "") == agent_id), None)
        if agent is not None and self._is_main_agent(agent):
            self._paint_main_card(agent)
        if agent is None:
            return
        icon = QIcon(self._badge(agent, 28))
        for index in range(self.agent_list.count()):
            item = self.agent_list.item(index)
            if str(item.data(Qt.ItemDataRole.UserRole) or "") == agent_id:
                item.setIcon(icon)
        badge = self._badge(agent, 20)
        transcript = getattr(self, "transcript", None)
        if transcript is None:
            return
        for bubble in transcript.findChildren(Bubble):
            if bubble.speaker_id == agent_id:
                bubble.set_speaker_badge(badge)

    def _set_main_activity(self, state: str, tip: str = "") -> None:
        glyph = activity_icon(state)
        self.main_card_icon.setText(glyph)
        self.main_card_icon.setToolTip(tip or "")
        self.main_card_icon.setVisible(bool(glyph))

    def _member_ids(self, room: dict | None) -> list[str]:
        return [str(item) for item in ((room or {}).get("member_ids") or []) if str(item)]

    def _is_main_room(self, room: dict | None) -> bool:
        if not room or not room.get("id"):
            return False
        chosen = getattr(self, "_main_room", None)
        if chosen and chosen.get("id"):
            return room.get("id") == chosen.get("id")
        found = self._main_room_of([room])
        return bool(found and found.get("id") == room.get("id"))

    def _main_room_of(self, rooms) -> dict | None:
        """The owner's DM. `main_agent_id` wins; a DM named Main or Hero is only the fallback for old data."""
        rows = list(rooms or [])
        agent_id = str(getattr(self, "_main_agent_id", "") or "")
        if agent_id:
            matches = [
                room for room in rows
                if str(room.get("kind") or "") == "dm" and agent_id in self._member_ids(room)
            ]
            sole = [room for room in matches if self._member_ids(room) == [agent_id]]
            if sole:
                return sole[0]
            return matches[0] if matches else None
        for room in rows:
            if str(room.get("kind") or "") == "dm" and str(room.get("name") or "") in {"Main", "Hero"}:
                return room
        return None

    def _eche_room_of(self, rooms) -> dict | None:
        """The Eche owner's DM. Only that room leaves the chat list. The agent stays visible."""
        agent_id = str(getattr(self, "_eche_agent_id", "") or "")
        if not agent_id:
            return None
        for room in rooms or []:
            if self._member_ids(room) != [agent_id]:
                continue
            kind = str(room.get("kind") or "")
            name = str(room.get("name") or "")
            if kind == "dm" or name == "Eche":
                return room
        return None

    def _resolved_main_id(self, rooms) -> str:
        known = str(getattr(self, "_main_agent_id", "") or "")
        if known:
            return known
        members = self._member_ids(self._main_room_of(rooms))
        if len(members) == 1:
            return members[0]
        return ""

    def _is_main_agent(self, agent: dict | None) -> bool:
        agent_id = str((agent or {}).get("id") or "")
        known = str(getattr(self, "_main_agent_id", "") or "")
        return bool(agent_id and known and agent_id == known)

    # --- Draggable side-menu tabs: reorder, and pop standalone apps out -------------------
    def _setup_tab_drag(self) -> None:
        from waerhouse import standalone as sa

        rail = self.nav_rail
        keys: dict = {
            self.chat_page: "chat",
            self.agents_page: "agents",
            self.eche_page: "eche",
            self.models_page: "models",
            self.lab_page: "lab",
            self.resources_page: "resources",
            self.settings_page: "settings",
        }
        if getattr(self, "media_page", None) is not None:
            keys[self.media_page] = "media"
        for ext_id, page in getattr(self, "extension_pages", {}).items():
            keys[page] = ext_id
        rail.tab_keys = keys
        self._tab_pages_by_key = {key: page for page, key in keys.items()}
        self._extensions_by_id = {}
        try:
            from waerhouse import extensions as _extensions

            self._extensions_by_id = {e.id: e for e in _extensions.registry().desktop_tabs()}
        except Exception:
            pass
        self._popped_tabs: dict = {}   # key -> (original page, placeholder, process or None)
        self._standalone_procs: dict = {}
        rail.standalone_lookup = self._standalone_spec
        try:
            rail.saved_order = sa.load_tab_order()
        except Exception:
            rail.saved_order = []
        drag = rail._drag()
        drag.reordered.connect(self._on_tabs_reordered)
        drag.popped_out.connect(self._on_tab_popped_out)
        self._popout_timer = QTimer(self)
        self._popout_timer.setInterval(1500)
        self._popout_timer.timeout.connect(self._check_popped_tabs)

    def _standalone_spec(self, key: str):
        from waerhouse import standalone as sa

        return sa.spec_for_tab(key, getattr(self, "_extensions_by_id", {}))

    def _on_tabs_reordered(self, keys: list) -> None:
        from waerhouse import standalone as sa

        rail = self.nav_rail
        try:
            previous = sa.load_tab_order()
        except Exception:
            previous = list(rail.saved_order)
        stored = sa.keep_absent_keys(list(keys), previous)
        rail.saved_order = stored
        try:
            sa.save_tab_order(stored)
        except Exception:
            pass
        current = self.main_tabs.currentWidget()
        rail.rebuild()
        if current is not None:
            rail.sync()

    def _on_tab_popped_out(self, key: str) -> None:
        from waerhouse import standalone as sa

        spec = self._standalone_spec(key)
        action = sa.decide_drag_out(spec, already_out=key in self._popped_tabs)
        if action == sa.SNAP_BACK:
            return
        if action == sa.ALREADY_OUT:
            return
        if action == sa.OFFER_INSTALL:
            self._offer_standalone_install(spec)
            return
        self._launch_standalone(spec)

    def _offer_standalone_install(self, spec) -> str:
        from PySide6.QtGui import QDesktopServices
        from PySide6.QtCore import QUrl

        from waerhouse.ui.tab_popout import StandaloneInstallDialog

        dialog = StandaloneInstallDialog(spec, self)
        dialog.exec()
        choice = dialog.choice
        dialog.deleteLater()
        if choice == "download":
            url = spec.download_url()
            if url:
                QDesktopServices.openUrl(QUrl(url))
        elif choice == "install" and spec.installer == "eche":
            self._install_eche_from_popout()
        elif choice == "install" and spec.can_auto_install():
            self._install_standalone_with_progress(spec)
        return choice

    def _install_standalone_with_progress(self, spec) -> None:
        from waerhouse.ui.standalone_install_ui import StandaloneInstallProgressDialog

        dlg = StandaloneInstallProgressDialog(spec, self)
        dlg.installed.connect(lambda _aid: self._on_standalone_installed(_aid))
        dlg.launch_requested.connect(lambda _aid: self._launch_installed_standalone(_aid))
        dlg.exec()
        dlg.deleteLater()

    def _on_standalone_installed(self, app_id: str) -> None:
        from waerhouse import extensions as _extensions
        from waerhouse.ui.extension_page import ExtensionHostPage

        _extensions.discover(force=True)
        ext = _extensions.registry().get(app_id)
        if ext is not None and ext.has_desktop:
            self._extensions_by_id[ext.id] = ext
            if ext.id not in self.extension_pages:
                try:
                    page = ext.desktop_widget_factory(self, ext) if ext.desktop_widget_factory else ExtensionHostPage(ext, self)
                except Exception:
                    page = ExtensionHostPage(ext, self)
                self.extension_pages[ext.id] = page
                self.main_tabs.addTab(page, ext.label)
                if hasattr(self, "nav_rail"):
                    self.nav_rail.tab_keys[page] = ext.id
                    self._tab_pages_by_key[ext.id] = page
                    self.nav_rail.rebuild()
        self._refresh_standalone_migration()

    def _launch_installed_standalone(self, app_id: str) -> None:
        spec = self._standalone_spec(app_id)
        if spec is not None:
            self._launch_standalone(spec)

    def _refresh_standalone_migration(self, settings: dict | None = None) -> None:
        try:
            from waerhouse.standalone_migration import check_migration

            cfg = settings
            if cfg is None:
                try:
                    cfg = dict(self.client.get_settings() or {})
                except Exception:
                    cfg = {}
            data = check_migration(settings=cfg)
            if hasattr(self, "migration_banner"):
                self.migration_banner.apply_state(data)
        except Exception:
            pass

    def _install_standalone_from_migration(self, app_ids: list) -> None:
        from waerhouse.standalone_installer import known_spec

        for app_id in list(app_ids or []):
            spec = known_spec(str(app_id))
            if spec is not None:
                self._install_standalone_with_progress(spec)

    def _dismiss_standalone_migration(self, app_ids: list) -> None:
        try:
            from waerhouse.standalone_migration import dismiss_migration

            dismiss_migration(list(app_ids or []))
        except Exception:
            pass

    def _install_eche_from_popout(self) -> None:
        """Reuse the Eche tab's own installer flow."""
        panel = getattr(self, "eche_panel", None)
        install = getattr(panel, "_eche_install", None)
        self.main_tabs.setCurrentWidget(self.eche_page)
        if callable(install):
            install()
            return
        client = getattr(self, "client", None)
        run = getattr(self, "_run", None)
        if callable(getattr(client, "eche_install", None)) and callable(run):
            run(client.eche_install, lambda _row: None)

    def _launch_standalone(self, spec) -> bool:
        from waerhouse import standalone as sa

        proc = None
        try:
            if spec.builtin == "eche":
                proc = self._open_eche_window()
            else:
                existing = self._standalone_procs.get(spec.key)
                if existing is None or existing.poll() is not None:
                    proc = sa.launch_standalone(spec)
                    self._standalone_procs[spec.key] = proc
                else:
                    proc = existing
        except Exception as exc:
            self.statusBar().showMessage(f"Could not open {spec.label}: {exc}", 6000)
            return False
        self._show_standalone_placeholder(spec, proc)
        return True

    def _eche_home(self):
        from waerhouse.paths import data_dir

        return data_dir()

    def _open_eche_window(self):
        """Open Eche's own window from the managed install.

        If the Waerhouse-hosted Eche is running, stop it first (remembering that), then hold
        Eche's data-folder lock while the window is open so the hosted Eche cannot start too.
        """
        from waerhouse.eche import gui_app

        home = self._eche_home()
        gui_app.ensure_gui(home)
        client = getattr(self, "client", None)
        status = {}
        try:
            status = dict(client.eche_status() or {}) if callable(getattr(client, "eche_status", None)) else {}
        except Exception:
            status = {}
        was_running = bool(status.get("running"))
        if was_running:
            stop = getattr(client, "eche_stop", None)
            if not callable(stop):
                raise RuntimeError("Eche is running here and cannot be stopped from here.")
            stop()
        lock = gui_app.WindowLock(home)
        if not lock.acquire():
            if was_running and callable(getattr(client, "eche_start", None)):
                try:
                    client.eche_start()
                except Exception:
                    pass
            raise RuntimeError("Eche's data folder is in use. Close the other Eche first.")
        try:
            proc = gui_app.launch_gui(home)
        except Exception:
            lock.release()
            if was_running and callable(getattr(client, "eche_start", None)):
                try:
                    client.eche_start()
                except Exception:
                    pass
            raise
        self._eche_window = {"proc": proc, "lock": lock, "resume": was_running}
        try:
            gui_app.write_state(home, pid=int(getattr(proc, "pid", 0) or 0), resume_hosted=was_running)
        except Exception:
            pass
        return proc

    def _finish_eche_window(self) -> None:
        """The window closed: release the lock and restart the hosted Eche if it ran before."""
        state = getattr(self, "_eche_window", None)
        if not state:
            return
        self._eche_window = None
        try:
            state["lock"].release()
        except Exception:
            pass
        try:
            from waerhouse.eche import gui_app

            gui_app.clear_state(self._eche_home())
        except Exception:
            pass
        if state.get("resume"):
            client = getattr(self, "client", None)
            start = getattr(client, "eche_start", None)
            if callable(start):
                run = getattr(self, "_run", None)
                try:
                    if callable(run):
                        run(start, lambda _row: None)
                    else:
                        start()
                except Exception:
                    pass

    def _show_standalone_placeholder(self, spec, proc) -> None:
        from waerhouse.ui.tab_popout import StandaloneRunningPage

        key = spec.key
        page = self._tab_pages_by_key.get(key)
        if page is None or key in self._popped_tabs:
            return
        index = self.main_tabs.indexOf(page)
        if index < 0:
            return
        text = self.main_tabs.tabText(index)
        if spec.builtin == "eche":
            detail = ("Eche's own window is open. While it is open, Eche cannot also be started from this tab, "
                      "so the bot never runs twice. The Eche tab comes back here when the window closes, or press Bring back.")
        else:
            detail = f"The {spec.label} tab comes back here when {spec.label} closes, or press Bring back."
        placeholder = StandaloneRunningPage(spec.label, detail, self)
        placeholder.bring_back.connect(lambda k=key: self._bring_back_tab(k))
        was_current = self.main_tabs.currentWidget() is page
        self.main_tabs.removeTab(index)
        self.main_tabs.insertTab(index, placeholder, text)
        self.nav_rail.tab_keys[placeholder] = key
        self._popped_tabs[key] = (page, placeholder, proc)
        if was_current:
            self.main_tabs.setCurrentWidget(placeholder)
        self.nav_rail.rebuild()
        if not self._popout_timer.isActive():
            self._popout_timer.start()

    def _bring_back_tab(self, key: str) -> None:
        entry = self._popped_tabs.pop(key, None)
        if entry is None:
            return
        page, placeholder, proc = entry
        if key == "eche" and not self._standalone_still_running(key, proc):
            self._finish_eche_window()
        index = self.main_tabs.indexOf(placeholder)
        if index >= 0:
            text = self.main_tabs.tabText(index)
            was_current = self.main_tabs.currentWidget() is placeholder
            self.main_tabs.removeTab(index)
            self.main_tabs.insertTab(index, page, text)
            if was_current:
                self.main_tabs.setCurrentWidget(page)
        self.nav_rail.tab_keys.pop(placeholder, None)
        placeholder.deleteLater()
        self.nav_rail.rebuild()
        if not self._popped_tabs and not getattr(self, "_eche_window", None):
            self._popout_timer.stop()

    def _standalone_still_running(self, key: str, proc) -> bool:
        if proc is None:
            return False
        if proc is None:
            return False
        try:
            return proc.poll() is None
        except Exception:
            return False

    def _check_popped_tabs(self) -> None:
        for key, (_page, _placeholder, proc) in list(self._popped_tabs.items()):
            if not self._standalone_still_running(key, proc):
                if key == "eche":
                    self._finish_eche_window()
                self._bring_back_tab(key)
        # Bring back was pressed while Eche's window stayed open: finish once it really closes.
        state = getattr(self, "_eche_window", None)
        if state and "eche" not in self._popped_tabs:
            try:
                closed = state["proc"].poll() is not None
            except Exception:
                closed = True
            if closed:
                self._finish_eche_window()
                self._popout_timer.stop()

    def _tab_key(self) -> str:
        from waerhouse.main_agent.tab_guides import TABS

        current = self.main_tabs.currentWidget()
        for key, attr in (("chat", "chat_page"), ("agents", "agents_page"), ("eche", "eche_page"),
                          ("models", "models_page"), ("lab", "lab_page"), ("settings", "settings_page"),
                          ("resources", "resources_page"), ("media", "media_page")):
            if current is not None and current is getattr(self, attr, None):
                return key
        for ext_id, ext_page in getattr(self, "extension_pages", {}).items():
            if current is not None and current is ext_page:
                return ext_id
        index = self.main_tabs.currentIndex()
        if 0 <= index < len(TABS):
            return TABS[index]
        return ""

    def _on_agents_tab(self) -> bool:
        return self.main_tabs.currentWidget() is self.agents_page

    def _on_ask_hero_shortcut(self) -> None:
        """Ctrl+0. The Agents tab already has a DM button on the Hero tile, so this does nothing there."""
        if self._on_agents_tab():
            return
        self.open_main_dm()

    def _sync_ask_hero(self) -> None:
        """Hide the corner button on Agents, where the tile's DM button already does the same job.

        Switching to Agents also closes the drawer. Opening it from the tile on Agents is unchanged.
        """
        on_agents = self._on_agents_tab()
        ask = getattr(self, "ask_hero", None)
        if ask is not None:
            ask.setVisible(not on_agents)
        drawer = getattr(self, "hero_drawer", None)
        if on_agents and drawer is not None:
            drawer.close_drawer()

    def open_main_dm(self) -> None:
        """Open Ask Hero over the current tab. The chat tab stays where it is."""
        eche = getattr(self, "eche_drawer", None)
        if eche is not None:
            eche.close_drawer()
        room = getattr(self, "_main_room", None)
        if room:
            self._focus_main_room(room)
            return
        if getattr(self, "_hero_refresh_pending", False):
            self.status_label.setText("Hero isn't ready yet — retrying…")
            return
        self.status_label.setText("Hero isn't ready yet — retrying…")
        self._hero_refresh_pending = True
        self.refresh(after=self._finish_hero_open, on_fail=self._hero_refresh_failed)

    def _focus_main_room(self, room: dict) -> None:
        eche = getattr(self, "eche_drawer", None)
        if eche is not None:
            eche.close_drawer()
        drawer = getattr(self, "hero_drawer", None)
        if drawer is None:
            return
        drawer.open_room(room, self._tab_key())

    def open_eche_dm(self) -> None:
        """Open DM Eche over the current tab. Does not start Eche."""
        hero = getattr(self, "hero_drawer", None)
        if hero is not None:
            hero.close_drawer()
        drawer = getattr(self, "eche_drawer", None)
        if drawer is None:
            return
        try:
            room, running = self._bind_eche_dm()
        except Exception:
            self.status_label.setText("Eche's DM could not be opened. Details in logs.")
            return
        if not room or not room.get("id"):
            self.status_label.setText("Eche's DM could not be opened. Details in logs.")
            return
        drawer.open_room(room, self._tab_key(), running=running)

    def _bind_eche_dm(self) -> tuple[dict, bool]:
        host = getattr(self, "app_host", None)
        if host is not None and callable(getattr(host, "ensure_eche_agent", None)):
            info = host.ensure_eche_agent()
            room = dict((info or {}).get("room") or {})
            self._eche_agent_id = str((info or {}).get("agent_id") or "")
            self._eche_room = room
            running = bool(getattr(getattr(host, "eche", None), "running", False))
            return room, running
        from waerhouse.ui.eche_drawer import ensure_eche_room

        room = dict(ensure_eche_room(self.client) or {})
        members = [str(item) for item in (room.get("member_ids") or []) if str(item)]
        self._eche_agent_id = members[0] if len(members) == 1 else ""
        self._eche_room = room
        running = False
        status = getattr(self.client, "eche_status", None)
        if callable(status):
            try:
                running = bool((status() or {}).get("running"))
            except Exception:
                running = False
        return room, running

    def _finish_hero_open(self) -> None:
        if not getattr(self, "_hero_refresh_pending", False):
            return
        self._hero_refresh_pending = False
        room = getattr(self, "_main_room", None)
        if room:
            self._focus_main_room(room)
            return
        self.status_label.setText("Hero isn't set up. Open Settings on the Agents tab to check it.")

    def _hero_refresh_failed(self, message: str = "") -> None:
        """The retry's own refresh failed: the next click starts a fresh retry, and nothing opens on its own later."""
        self._hero_refresh_pending = False
        self.status_label.setText("Hero couldn't be loaded. Click it to try again. Details in logs.")

    def show_eche_tab(self) -> None:
        self.bring_to_front()
        page = getattr(self, "eche_page", None)
        if page is not None:
            self.main_tabs.setCurrentWidget(page)

    def _open_main_settings(self) -> None:
        agent = next((row for row in self._agents if self._is_main_agent(row)), None)
        if agent:
            self.open_agent(agent)
            return
        self.status_label.setText("No Hero agent found")
        page = getattr(self, "agents_page", None)
        if page is not None:
            self.main_tabs.setCurrentWidget(page)

    def _sync_notice_bar(self, text: str = "") -> None:
        """The bottom bar only appears for a short notice (an error, Hero missing), never as a process log."""
        bar = self.statusBar()
        if str(text or "").strip():
            bar.show()
        else:
            bar.hide()

    def _poll_status(self) -> None:
        if self._exit_requested or not callable(getattr(self.client, "status", None)):
            return
        if self._status_thread is not None and self._status_thread.isRunning():
            return  # the last ask is still out: skip this tick
        thread = CallThread(self.client.status)
        thread.done.connect(self._show_status)
        thread.failed.connect(lambda _m: None)  # a missed tick says nothing; the next one tries again
        self._status_thread = thread
        thread.start()

    def _show_status(self, snap) -> None:
        from waerhouse.status_probe import summary

        snap = snap if isinstance(snap, dict) else {}
        line, tip = summary(snap)
        self._last_status_snap = snap
        # The debug-style process line is no longer shown; it lives in the tooltip (and the runtime status card).
        previous = getattr(self, "_status_line", None)
        self._status_line = line
        self.status_label.setToolTip((line + chr(10) + tip).strip() if tip else line)
        if self.status_label.text() and self.status_label.text() == previous:
            self.status_label.setText("")  # an old process line left over from before: clear it
        rail = getattr(self, "nav_rail", None)
        if rail is not None:
            page = getattr(self, "resources_page", None)
            resources = getattr(page, "last_snapshot", None)
            try:
                rail.status_card.update_from(snap, resources)
            except Exception:
                pass
            rail.sync()
        self._apply_queue_extras(snap)
        self._paint_tray(snap)

    def _build_side(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("Side")
        frame.setMinimumWidth(200)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        title = QLabel("Waerhouse")
        title.setObjectName("Title")
        layout.addWidget(title)
        layout.addWidget(self._panel("Rooms"))
        self.room_list = QListWidget()
        self.room_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.room_list.customContextMenuRequested.connect(self._room_menu)
        self.room_list.currentRowChanged.connect(self._room_changed)
        layout.addWidget(self.room_list, 1)
        new_room = QPushButton("+ New room")
        new_room.setObjectName("newRoom")
        new_room.clicked.connect(self._new_room)
        layout.addWidget(new_room)
        return frame

    def _build_agents_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("agentsPage")
        splitter = QSplitter()
        side = QWidget()
        layout = QVBoxLayout(side)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self._panel("Agents"))
        self.agent_list = QListWidget()
        self.agent_list.setIconSize(QSize(28, 28))
        self.agent_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.agent_list.customContextMenuRequested.connect(self._agent_menu)
        self.agent_list.itemDoubleClicked.connect(self._edit_selected_agent)
        self.agent_list.currentItemChanged.connect(self._agent_changed)
        layout.addWidget(self.agent_list, 1)
        agent_row = QHBoxLayout()
        new_agent = QPushButton("+ New agent")
        new_agent.setObjectName("newAgent")
        new_agent.clicked.connect(self._new_agent_inline)
        edit_agent = QPushButton("Edit")
        edit_agent.setObjectName("editAgent")
        edit_agent.clicked.connect(self._edit_selected_agent)
        agent_row.addWidget(new_agent, 2)
        agent_row.addWidget(edit_agent, 1)
        layout.addLayout(agent_row)
        self.agent_host = QWidget()
        self.agent_host.setObjectName("agentHost")
        self._agent_host_layout = QVBoxLayout(self.agent_host)
        self._agent_host_layout.setContentsMargins(0, 0, 0, 0)
        self._agent_form = None
        self.agent_editor = None
        splitter.addWidget(side)
        splitter.addWidget(self.agent_host)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([220, 760])
        outer = QVBoxLayout(page)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)
        outer.addWidget(self._build_main_card())
        outer.addWidget(splitter, 1)
        return page

    def _card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        frame = QFrame()
        frame.setProperty("card", "true")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(self._panel(title))
        return frame, layout

    def _form(self) -> QFormLayout:
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(8)
        return form

    def _build_models_page(self) -> QWidget:
        """Local models and media models. Cloud keys live on Settings. The settings dialog keeps hidden copies."""
        page = QWidget()
        page.setObjectName("modelsPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        tabs.setObjectName("modelsTabs")
        self.models_tabs = tabs
        tabs.tabBar().setObjectName("subTabs")

        binder = SettingsDialog(self.client, page, autoload=False)
        binder.hide()
        binder.setObjectName("modelsSettingsBinder")
        binder.changed.connect(self._after_settings)
        self.models_binder = binder

        local_page = QWidget()
        local_page.setObjectName("localModelsPage")
        local_layout = QVBoxLayout(local_page)
        local_layout.setContentsMargins(0, 0, 0, 0)
        local_layout.setSpacing(0)
        local_scroll = QScrollArea()
        local_scroll.setWidgetResizable(True)
        local_scroll.setFrameShape(QFrame.Shape.NoFrame)
        local_body = QWidget()
        local_body_layout = QVBoxLayout(local_body)
        local_body_layout.setContentsMargins(12, 12, 12, 12)
        local_body_layout.setSpacing(12)
        from waerhouse.ui.runtime_page import RuntimePage

        self.runtime_page = RuntimePage(self.client, local_body)
        local_body_layout.addWidget(self.runtime_page)
        local_card, local_box = self._card("Local models")
        local_form = self._form()
        local_box.addLayout(local_form)
        local_body_layout.addWidget(local_card)
        local_body_layout.addStretch(1)
        local_scroll.setWidget(local_body)
        local_layout.addWidget(local_scroll, 1)
        local_save = QPushButton("Save")
        local_save.setObjectName("localModelsSave")
        local_save.clicked.connect(lambda _checked=False: binder.save_local_models(self.runtime_page.fields()))
        local_save.setMinimumWidth(120)
        local_save.setMaximumWidth(160)
        local_save_row = QHBoxLayout()
        local_save_row.setContentsMargins(12, 6, 12, 10)
        local_save_row.addStretch(1)
        local_save_row.addWidget(local_save)
        local_layout.addLayout(local_save_row)

        media_page = QWidget()
        media_page.setObjectName("mediaModelsPage")
        media_layout = QVBoxLayout(media_page)
        media_layout.setContentsMargins(12, 12, 12, 12)
        media_layout.setSpacing(12)
        media_scroll = QScrollArea()
        media_scroll.setWidgetResizable(True)
        media_scroll.setFrameShape(QFrame.Shape.NoFrame)
        media_body = QWidget()
        media_body_layout = QVBoxLayout(media_body)
        media_body_layout.setContentsMargins(0, 0, 0, 0)
        media_body_layout.setSpacing(12)
        status_card, status_box = self._card("Local media")
        media_form = self._form()
        status_box.addLayout(media_form)
        media_body_layout.addWidget(status_card)
        group_forms = {}
        for title in binder.model_groups:
            card, box = self._card(title)
            form = self._form()
            box.addLayout(form)
            media_body_layout.addWidget(card)
            group_forms[title] = form
        storage_card, storage_box = self._card("Models folder")
        storage_form = self._form()
        storage_box.addLayout(storage_form)
        media_body_layout.addWidget(storage_card)
        media_body_layout.addStretch(1)
        media_scroll.setWidget(media_body)
        media_layout.addWidget(media_scroll, 1)
        media_save = QPushButton("Save")
        media_save.setObjectName("mediaModelsSave")
        media_save.clicked.connect(binder.save_media_models)
        media_save.setMinimumWidth(120)
        media_save.setMaximumWidth(160)
        media_save_row = QHBoxLayout()
        media_save_row.addStretch(1)
        media_save_row.addWidget(media_save)
        media_layout.addLayout(media_save_row)

        binder.place_on_models(local_form, media_form, group_forms, storage_form)
        tabs.addTab(local_page, "Local runtime")
        tabs.addTab(media_page, "Media models")
        layout.addWidget(tabs)
        return page

    def show_providers_tab(self) -> None:
        """Cloud keys. The old Providers tab is gone."""
        self.main_tabs.setCurrentWidget(self.settings_page)
        cloud = getattr(self, "cloud_page", None)
        if cloud is not None:
            self.settings_tabs.setCurrentWidget(cloud)

    def _build_settings_page(self) -> QWidget:
        """General, Safety, Runs, and Devices. One Save writes every settings key except the Models tab's."""
        page = QWidget()
        page.setObjectName("settingsPage")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        tabs = QTabWidget()
        tabs.setObjectName("settingsTabs")
        self.settings_tabs = tabs
        tabs.tabBar().setObjectName("subTabs")

        binder = SettingsDialog(self.client, page, autoload=False)
        binder.hide()
        binder.setObjectName("settingsBinder")
        binder.changed.connect(self._after_settings)
        self.settings_binder = binder

        def scrolled(object_name: str):
            host = QWidget()
            host.setObjectName(object_name)
            outer = QVBoxLayout(host)
            outer.setContentsMargins(0, 0, 0, 0)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            body = QWidget()
            body_layout = QVBoxLayout(body)
            body_layout.setContentsMargins(12, 12, 12, 12)
            body_layout.setSpacing(12)
            scroll.setWidget(body)
            outer.addWidget(scroll)
            return host, body_layout

        def card_form(title: str, body_layout: QVBoxLayout) -> QFormLayout:
            card, box = self._card(title)
            form = self._form()
            box.addLayout(form)
            body_layout.addWidget(card)
            return form

        general, general_layout = scrolled("settingsGeneral")
        safety, safety_layout = scrolled("settingsSafety")
        runs, runs_layout = scrolled("settingsRuns")
        devices, devices_layout = scrolled("settingsDevices")
        cloud, cloud_layout = scrolled("settingsCloud")
        from waerhouse.ui.cloud_keys import CloudKeysCard

        self.cloud_keys = CloudKeysCard(self.client, cloud)
        cloud_layout.addWidget(self.cloud_keys)
        cloud_layout.addStretch(1)
        self.cloud_page = cloud
        general_form = card_form("General", general_layout)
        safety_form = card_form("Safety", safety_layout)
        runs_form = card_form("Runs", runs_layout)
        collab_form = card_form("Collaboration mode", runs_layout)
        swarm_form = card_form("Process swarm", runs_layout)
        devices_form = card_form("Access", devices_layout)
        paired, paired_box = self._card("Paired devices")
        devices_layout.addWidget(paired)
        binder.place_on_settings(
            general_form, safety_form, runs_form, devices_form, paired_box,
            collab_form, swarm_form, devices_titled=False,
        )
        for body in (general_layout, safety_layout, runs_layout, devices_layout):
            body.addStretch(1)
        tabs.addTab(general, "General")
        tabs.addTab(safety, "Safety")
        tabs.addTab(runs, "Runs")
        tabs.addTab(devices, "Devices")
        tabs.addTab(cloud, "Cloud")
        mobile, mobile_layout = scrolled("settingsMobile")
        from waerhouse.ui.mobile_settings import MobileSettingsPanel

        self.mobile_panel = MobileSettingsPanel()
        mobile_layout.addWidget(self.mobile_panel)
        mobile_layout.addStretch(1)
        self.mobile_page = mobile
        tabs.addTab(mobile, "Mobile")
        layout.addWidget(tabs, 1)
        binder.save_btn.setVisible(True)
        binder.save_btn.clicked.connect(self.cloud_keys.save)
        save_row = QHBoxLayout()
        save_row.setContentsMargins(12, 0, 12, 12)
        save_row.addStretch(1)
        binder.save_btn.setMinimumWidth(120)
        binder.save_btn.setMaximumWidth(160)
        save_row.addWidget(binder.save_btn)
        layout.addLayout(save_row)
        return page

    def show_settings_tab(self) -> None:
        self.main_tabs.setCurrentWidget(self.settings_page)
        self.settings_tabs.setCurrentIndex(0)

    def attach_mobile(self, service) -> None:
        """The phone server. The Mobile tab starts and stops it without restarting the app."""
        self.mobile = service
        panel = getattr(self, "mobile_panel", None)
        if panel is not None:
            panel.bind(service)
        dialog = self._live(getattr(self, "_settings", None))
        if dialog is not None and hasattr(dialog, "attach_mobile"):
            dialog.attach_mobile(service)

    def _build_chat(self) -> QWidget:
        frame = QWidget()
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        title_row = QHBoxLayout()
        title_row.setContentsMargins(16, 12, 16, 8)
        self.room_title = ElidedLabel("No room")
        self.room_title.setObjectName("Title")
        self.room_panel_toggle = QPushButton("Room ◂")
        self.room_panel_toggle.setObjectName("roomPanelToggle")
        self.room_panel_toggle.setCheckable(True)
        self.room_panel_toggle.setToolTip("Show or hide this room's details.")
        self.room_panel_toggle.clicked.connect(self._toggle_room_panel)
        title_row.addWidget(self.room_title, 1)
        title_row.addWidget(self.room_panel_toggle)
        layout.addLayout(title_row)
        from waerhouse.ui.workspace_bar import WorkspaceBar

        self.workspace_bar = WorkspaceBar()
        self.workspace_bar.browse_clicked.connect(self._browse_workspace)
        self.workspace_bar.reset_clicked.connect(self._reset_workspace)
        self.workspace_bar.sandbox_toggled.connect(self._toggle_sandbox)
        layout.addWidget(self.workspace_bar)
        self.setup_status = QLabel("")
        self.setup_status.setObjectName("setupStatus")
        self.setup_status.setWordWrap(True)
        self.setup_status.setContentsMargins(16, 0, 16, 6)
        self.setup_status.setVisible(False)
        layout.addWidget(self.setup_status)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("chatScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.transcript = QWidget()
        self.chat_layout = QVBoxLayout(self.transcript)
        self.chat_layout.setContentsMargins(16, 8, 16, 8)
        self.chat_layout.setSpacing(8)
        self.chat_layout.addStretch(1)
        self.scroll.setWidget(self.transcript)
        # Stay pinned to the newest message while the reader is at the bottom, however the
        # chat area changes size (new bubbles, an indicator row appearing or going away).
        self._stick = True
        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(self._on_scroll_value)
        bar.rangeChanged.connect(self._on_scroll_range)
        layout.addWidget(self.scroll, 1)
        self._chat_layout_root = layout
        self.queue_label = QLabel("")
        self.queue_label.setObjectName("queueIndicator")
        self.queue_label.setWordWrap(True)
        self.queue_label.setContentsMargins(16, 0, 16, 4)
        self.queue_label.setVisible(False)
        layout.addWidget(self.queue_label)
        self.queue_actions = QWidget()
        self.queue_actions.setObjectName("queueActions")
        self.queue_actions_layout = QHBoxLayout(self.queue_actions)
        self.queue_actions_layout.setContentsMargins(16, 0, 16, 4)
        self.queue_actions_layout.setSpacing(6)
        self.queue_actions.setVisible(False)
        layout.addWidget(self.queue_actions)
        composer = QFrame()
        composer.setObjectName("Composer")
        composer.setProperty("card", "true")
        box = QVBoxLayout(composer)
        box.setContentsMargins(12, 12, 12, 12)
        box.setSpacing(8)
        reply_row = QHBoxLayout()
        self.reply_thumb = QLabel("")
        self.reply_thumb.setObjectName("replyThumb")
        self.reply_thumb.setFixedSize(THUMB_PX, THUMB_PX)
        self.reply_thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.reply_thumb.setVisible(False)
        self.reply_label = ElidedLabel("")
        self.reply_label.setObjectName("replyTarget")
        self.reply_clear = QPushButton("×")
        self.reply_clear.setObjectName("replyClear")
        self.reply_clear.setFixedWidth(28)
        self.reply_clear.clicked.connect(self.clear_reply_target)
        reply_row.addWidget(self.reply_thumb)
        reply_row.addWidget(self.reply_label, 1)
        reply_row.addWidget(self.reply_clear)
        self.reply_label.setVisible(False)
        self.reply_clear.setVisible(False)
        box.addLayout(reply_row)
        # The chips sit in a strip that scrolls sideways: any number of them (up to the limit) at any window width.
        self.attach_bar = QScrollArea()
        self.attach_bar.setObjectName("attachBar")
        self.attach_bar.setFrameShape(QFrame.Shape.NoFrame)
        self.attach_bar.setWidgetResizable(True)
        self.attach_bar.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.attach_bar.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.attach_bar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.attach_bar.setMinimumWidth(0)
        chip_side = 64 + 8  # thumbnail plus the chip's top and bottom margins
        bar = self.attach_bar.style().pixelMetric(QStyle.PixelMetric.PM_ScrollBarExtent)
        self.attach_bar.setFixedHeight(chip_side + bar)
        strip = QWidget()
        strip.setObjectName("attachStrip")
        self.attach_row = QHBoxLayout(strip)
        self.attach_row.setContentsMargins(0, 0, 0, 0)
        self.attach_row.setSpacing(8)
        self.attach_bar.setWidget(strip)
        self.attach_bar.setVisible(False)
        box.addWidget(self.attach_bar)
        self.composer = Composer(self._send)
        self.composer.media_pasted.connect(self._add_pending)
        box.addWidget(self.composer)
        buttons = QHBoxLayout()
        self.attach = QPushButton("Attach")
        self.attach.setObjectName("attachImage")
        self.attach.clicked.connect(self._attach)
        self.attach.setVisible(False)
        self.attach_label = QLabel("")
        self.attach_label.setObjectName("Muted")
        self.attach_label.setMinimumWidth(1)  # a long attachment note may be clipped instead of widening the window
        send = QPushButton("Send")
        send.setObjectName("sendButton")
        send.clicked.connect(self._send)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setObjectName("stopButton")
        self.stop_btn.setToolTip("Stop this room's run, including queued GPU jobs")
        self.stop_btn.clicked.connect(self._stop_run)
        self.composer_target_label = QLabel("Reply from")
        self.composer_target_label.setObjectName("Muted")
        self.composer_target_label.setMinimumWidth(0)
        self.composer_target_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.composer_target = QComboBox()
        self.composer_target.setObjectName("composerTarget")
        self.composer_target.setToolTip("Reply from")
        self.composer_target.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.composer_target.setMinimumContentsLength(8)
        self.composer_target.setMinimumWidth(0)
        self.composer_target.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.composer_target.addItem("Room default", "")
        self.composer_target.setVisible(False)
        self.composer_target_label.setVisible(False)
        buttons.addWidget(self.attach)
        buttons.addWidget(self.attach_label)
        buttons.addStretch(1)
        buttons.addWidget(self.composer_target_label)
        buttons.addWidget(self.composer_target)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(send)
        box.addLayout(buttons)
        layout.addWidget(composer)
        return frame

    def _build_rail(self) -> QWidget:
        frame = QFrame()
        frame.setObjectName("Rail")
        frame.setMinimumWidth(180)  # narrow windows may squeeze the room rail; it opens at 260
        self.room_panel = frame
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.addWidget(self._panel("Room"))
        self.room_name = ElidedLabel("")
        self.room_name.setObjectName("Title")
        layout.addWidget(self.room_name)
        self.rename_btn = QPushButton("Rename")
        self.rename_btn.clicked.connect(self._rename_room)
        layout.addWidget(self.rename_btn)
        media_button = QPushButton("Media")
        media_button.setObjectName("roomMedia")
        media_button.setToolTip("Images and videos in this chat")
        media_button.clicked.connect(self._open_media_browser)
        layout.addWidget(media_button)
        delete_room = QPushButton("Delete")
        delete_room.setObjectName("deleteRoom")
        delete_room.clicked.connect(self._delete_current_room)
        self.delete_room_btn = delete_room
        layout.addWidget(delete_room)
        layout.addWidget(self._panel("Members"))
        self.members = QListWidget()
        self.members.itemDoubleClicked.connect(self._edit_member)
        layout.addWidget(self.members, 1)
        layout.addWidget(self._panel("No @mention"))
        self.default_reply = QComboBox()
        self.default_reply.setObjectName("defaultReply")
        self.default_reply.activated.connect(self._save_default_reply)
        layout.addWidget(self.default_reply)
        self.default_reply_note = QLabel("")
        self.default_reply_note.setObjectName("defaultReplyNote")
        self.default_reply_note.setWordWrap(True)
        self.default_reply_note.setStyleSheet(f"color: {TEXT_DIM};")
        self.default_reply_note.setVisible(False)
        layout.addWidget(self.default_reply_note)
        layout.addWidget(self._panel("Add to room"))
        self.member_add = QComboBox()
        layout.addWidget(self.member_add)
        self.add_member_btn = QPushButton("Add member")
        self.add_member_btn.clicked.connect(self._add_member)
        self.remove_member_btn = QPushButton("Remove")
        self.remove_member_btn.clicked.connect(self._remove_member)
        layout.addWidget(self.add_member_btn)
        layout.addWidget(self.remove_member_btn)
        layout.addStretch(1)
        return frame

    def _panel(self, text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setObjectName("PanelTitle")
        return label

    def refresh(self, *, after=None, on_fail=None) -> None:
        """Reload agents and rooms. `after` runs once this refresh is applied; `on_fail` replaces the status line
        message when it fails (only the Hero retry passes these)."""
        def work():
            payload = {
                "agents": self.client.list_agents(),
                "rooms": self.client.list_rooms(),
            }
            try:
                payload["queue"] = self.client.queue()
            except Exception:
                payload["queue"] = {"running": None, "waiting": [], "resident_model": ""}
            if callable(getattr(self.client, "get_settings", None)):
                try:
                    payload["settings"] = self.client.get_settings() or {}
                except Exception:
                    pass
            return payload

        def applied(payload):
            self._apply_lists(payload)
            if callable(after):
                after()

        self._run(work, applied if callable(after) else self._apply_lists, failed=on_fail)

    def _apply_lists(self, payload) -> None:
        self._agents = list(payload.get("agents") or [])
        self._rooms = list(payload.get("rooms") or [])
        current = self._room_id
        from waerhouse.ui.theme import AMBER
        from waerhouse.ui.workspace_bar import room_marker

        ordered = self._ordered_rooms(self._rooms)
        settings = payload.get("settings")
        if isinstance(settings, dict):
            self._main_agent_id = str(settings.get("main_agent_id") or "")
            if "eche_agent_id" in settings:
                self._eche_agent_id = str(settings.get("eche_agent_id") or "")
        if not str(getattr(self, "_main_agent_id", "") or ""):
            found = self._resolved_main_id(ordered)
            if found:
                self._main_agent_id = found
        self._main_room = self._main_room_of(ordered)
        chosen = (self._main_room or {}).get("id")
        self._rooms = [room for room in ordered if not chosen or room.get("id") != chosen]
        eche_room = self._eche_room_of(self._rooms)
        if eche_room is not None:
            self._eche_room = eche_room
            self._rooms = [room for room in self._rooms if room.get("id") != eche_room.get("id")]
        lab = getattr(self, "lab_page", None)
        if lab is not None:
            try:
                lab.refresh_training()
            except Exception:
                pass
        self.room_list.blockSignals(True)
        self.room_list.clear()
        from waerhouse.delegation import is_delegation_room, is_eval_room
        from waerhouse.ui.new_chat import beaker_icon

        for room in self._rooms:
            locked = room.get("sandbox_locked") is not False
            item = QListWidgetItem(room_marker(locked) + (room.get("name") or "Room"))
            if not locked:
                item.setForeground(QColor(AMBER))
            if is_eval_room(room):
                item.setIcon(beaker_icon())
                item.setData(ROOM_EVAL_ROLE, True)
                item.setToolTip("Evaluation chat")
            elif is_delegation_room(room):
                item.setToolTip("Delegation chat")
            self._decorate_room_item(item, room)
            self.room_list.addItem(item)
        hero_current = bool(self._main_room and current == self._main_room.get("id"))
        restore = 0
        if not hero_current:
            for index, room in enumerate(self._rooms):
                if room.get("id") == current:
                    restore = index
                    break
        if self._rooms:
            self.room_list.setCurrentRow(restore)
        self.room_list.blockSignals(False)
        self._show_queue(payload.get("queue") or {})
        selected_id = ""
        form = getattr(self, "_agent_form", None)
        if form is not None:
            selected_id = str((form.agent or {}).get("id") or "")
        self.agent_list.blockSignals(True)
        self.agent_list.clear()
        main_agent = None
        restore_item = None
        for agent in self._agents:
            if self._is_main_agent(agent):
                main_agent = agent
                continue
            item = QListWidgetItem(agent.get("name") or "Agent")
            item.setData(Qt.ItemDataRole.UserRole, agent.get("id"))
            item.setIcon(QIcon(self._badge(agent, 28)))
            self.agent_list.addItem(item)
            if selected_id and str(agent.get("id") or "") == selected_id:
                restore_item = item
        if restore_item is not None:
            self.agent_list.setCurrentItem(restore_item)
        self.agent_list.blockSignals(False)
        self._paint_main_card(main_agent)
        if self._on_agents_tab():
            self._auto_select_agent()
        if self._rooms:
            self._show_room(self._rooms[restore])
        else:
            self._room_id = ""
            self.room_title.setText("No room")
            self.room_name.setText("")

    def _room_changed(self, index: int) -> None:
        if index < 0 or index >= len(self._rooms):
            return
        self._show_room(self._rooms[index])

    def _media_action(self, name: str, message: dict) -> None:
        """Share / Delete from a message bubble's menu. Everything stays on this computer."""
        media_id = str(message.get("media_id") or "")
        room_id = str(message.get("room_id") or self._room_id)
        if not media_id or not room_id:
            return
        if name == "Delete media":
            self.delete_media(room_id, media_id)
            return

        def work():
            return self.client.get_room_media(room_id, media_id)

        def done(payload):
            data, mime = payload
            if name == "Copy image":
                actions.copy_image(data, mime)
            else:
                actions.save_copy(self, media_id, data, mime, chooser=self._choose_save)

        self._run(work, done)

    def delete_media(self, room_id: str, media_id: str) -> None:
        """Confirm, then the host burns the file, its metadata and cached copies; the embed becomes 'Media deleted'."""
        if not self._ask_delete(self):
            return
        self._run(lambda: self.client.delete_room_media(room_id, media_id), lambda _r: self._media_deleted(media_id))

    def _media_deleted(self, media_id: str) -> None:
        self._thumbs.pop(media_id, None)
        for bubble in self.transcript.findChildren(Bubble):
            if bubble.message.get("media_id") == media_id:
                bubble.show_deleted()
            if media_id and bubble.quote_media_id() == media_id:
                bubble.quote_deleted()
        if media_id and self.reply_media() == media_id:
            self._reply_media = ""  # the target is gone: the reply stays a plain reply to the agent
            self.reply_thumb.clear()
            self.reply_thumb.setVisible(False)
            name = self.reply_label.property("agent_name") or "agent"
            self.reply_label.setText(f"Replying to {name}")
        browser = getattr(self, "_media_browser", None)
        if browser is not None:
            browser.remove_item(media_id)

    def _open_media_browser(self) -> None:
        if not self._room_id or not self._media_ok:
            return
        from waerhouse.ui.media_browser import MediaBrowser
        from waerhouse.ui.window_guard import raise_window

        open_one = self._live(getattr(self, "_media_browser", None))
        if open_one is not None:  # the picture browser is already open for this chat
            raise_window(open_one)
            return
        self._close_media_browser()
        browser = MediaBrowser(self.client, self._room_id, self.room_name.text(), parent=self,
                               chooser=self._choose_save, asker=self._ask_delete)
        browser.deleted.connect(self._media_deleted)
        self._media_browser = browser
        browser.show()

    def _close_media_browser(self) -> None:
        browser = getattr(self, "_media_browser", None)
        self._media_browser = None
        if browser is not None:
            browser.close()
            browser.deleteLater()

    def _show_room(self, room: dict) -> None:
        if self._is_main_room(room):
            return  # the Hero DM is the drawer, never a row in this chat
        room_changed = (room.get("id") or "") != self._room_id
        if room_changed:
            self._close_media_browser()  # the browser is for one chat only
        self._stick = True
        self._room_id = room.get("id") or ""
        if self._is_main_room(room):
            self.room_title.setText("Hero DM")
        else:
            self.room_title.setText(room.get("name") or "Room")
        self.room_name.setText(room.get("name") or "")
        main_dm = self._is_main_room(room)
        self.rename_btn.setVisible(not main_dm)
        self.delete_room_btn.setVisible(not main_dm)
        self._show_workspace(room)
        self._show_setup_status(room)
        member_ids = list(room.get("member_ids") or [])
        by_id = {agent.get("id"): agent for agent in self._agents}
        self.members.clear()
        names = []
        for agent_id in member_ids:
            agent = by_id.get(agent_id)
            if not agent:
                continue
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, agent_id)
            slot = MemberSlot(agent_id, agent.get("name") or agent_id, self._open_tool_history)
            slot.set_activity(self._activity.get(agent_id) or "", self._activity_tip(agent_id))
            hint = slot.sizeHint()
            hint.setHeight(max(hint.height(), 32))
            item.setSizeHint(hint)
            self.members.addItem(item)
            self.members.setItemWidget(item, slot)
            names.append(agent.get("name") or "")
        self.composer.set_names([name for name in names if name])
        shown_members = [by_id[i] for i in member_ids if i in by_id]
        self._fill_default_reply(room, shown_members)
        self._fill_composer_target(room, shown_members, reset=room_changed)
        self.member_add.clear()
        for agent in self._agents:
            if agent.get("id") not in member_ids:
                self.member_add.addItem(agent.get("name") or "Agent", agent.get("id"))
        self._load_messages()

    def current_room_id(self) -> str:
        return self._room_id

    def visible_text(self) -> str:
        parts = []
        for label in self.findChildren(QLabel):
            parts.append(label.text() or "")
        return "\n".join(parts)

    def _load_messages(self) -> None:
        room_id = self._room_id
        if not room_id:
            return

        def work():
            return self.client.list_messages(room_id, limit=80)

        def done(rows):
            if room_id != self._room_id:
                return
            self._clear_transcript()
            for row in rows or []:
                self._add_message(row)

        self._run(work, done)

    def _clear_transcript(self) -> None:
        self._seen.clear()
        while self.chat_layout.count():
            item = self.chat_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.chat_layout.addStretch(1)

    def _add_message(self, message: dict) -> None:
        if not message or message.get("room_id") not in {self._room_id, None, ""}:
            if message and message.get("room_id") != self._room_id:
                return
        mid = message.get("id") or ""
        if mid and mid in self._seen:
            return
        if mid:
            self._seen.add(mid)
        if message.get("reply_to") and not message.get("reply_to_name") and not message.get("reply_media_id"):
            who = next((a for a in self._agents if a.get("id") == message.get("reply_to")), None)
            if who and who.get("name"):
                message = dict(message)
                message["reply_to_name"] = who["name"]
        bubble = Bubble(message, on_reply=self.set_reply_target, on_media=self._media_action,
                        on_goto=self._goto_message, on_stop=self._stop_from_block)
        bubble.set_speaker_badge(self._message_badge(message))
        if self._rateable(message):
            bubble.add_rating(self._rate)
        stretch = self.chat_layout.takeAt(self.chat_layout.count() - 1)
        self.chat_layout.addWidget(bubble)
        speaker = str(message.get("speaker_id") or "")
        kind = message.get("kind") or "chat"
        if message.get("role") == "agent" and kind == "chat" and speaker:
            self._set_activity(speaker, "")
        elif speaker and self._activity.get(speaker):
            self._paint_activity(speaker)
        if stretch is not None:
            self.chat_layout.addItem(stretch)
        media_id = message.get("media_id") or ""
        if media_id and self._media_ok:
            self._load_thumb(bubble, media_id)
        quoted = bubble.quote_media_id()
        if quoted and bubble.quote is not None and self._media_ok:
            self._small_thumb(quoted, bubble.quote.set_thumb)
        if self._stick:
            QTimer.singleShot(0, self._scroll_bottom)

    def _rateable(self, message: dict) -> bool:
        """Thumbs only on the Worker's replies, and only in an evaluation chat."""
        from waerhouse.delegation import is_eval_room

        room = self._room_of(str(message.get("room_id") or self._room_id))
        if room is None or not is_eval_room(room):
            return False
        worker = str((room.get("delegation") or {}).get("worker_id") or "")
        return (message.get("role") == "agent" and (message.get("kind") or "chat") == "chat"
                and bool(worker) and str(message.get("speaker_id") or "") == worker)

    def _scroll_bottom(self) -> None:
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_scroll_value(self, value: int) -> None:
        bar = self.scroll.verticalScrollBar()
        self._stick = value >= bar.maximum() - 8

    def _on_scroll_range(self, _low: int, high: int) -> None:
        if self._stick:
            self.scroll.verticalScrollBar().setValue(high)

    def _at_bottom(self) -> bool:
        bar = self.scroll.verticalScrollBar()
        return self._stick or bar.value() >= bar.maximum() - 8

    def _keep_bottom(self, change) -> None:
        """Run a layout change (an indicator row appearing, changing, or going away).

        The indicators are their own rows between the chat and the composer, so the chat
        area shrinks or grows. If the reader was at the bottom, stay at the bottom.
        """
        was = self._at_bottom()
        change()
        if not was:
            return
        root = getattr(self, "_chat_layout_root", None)
        if root is not None:
            root.activate()
        self._scroll_bottom()
        QTimer.singleShot(0, self._scroll_bottom)
        QTimer.singleShot(60, self._scroll_bottom)

    def _goto_message(self, message_id: str) -> bool:
        """Scroll the chat to a message (the picture or clip a reply chip points at) and flash it. False when that
        message isn't in the chat shown."""
        for bubble in self.transcript.findChildren(Bubble):
            if bubble.message_id == message_id:
                self.scroll.ensureWidgetVisible(bubble, 0, 48)
                bubble.flash()
                return True
        return False

    def _small_thumb(self, media_id: str, apply) -> None:
        """A small preview of a picture (a clip's poster frame) for a reply chip, fetched once per media id."""
        pix = self._thumbs.get(media_id)
        if pix is not None:
            apply(pix)
            return

        def work():
            data, mime = self.client.get_media(media_id)
            from waerhouse.ui.video_embed import is_video, playable_file, poster_png

            if data and is_video(data, mime):
                try:
                    return poster_png(playable_file(media_id, data, mime)) or b""
                except OSError:
                    return b""  # the cache could not be written (logged there): no preview, no error for the user
            return data if str(mime).startswith("image") else b""

        def done(data):
            pix = QPixmap()
            if not data or not pix.loadFromData(data):
                return
            small = _fit_pixmap(pix)
            self._thumbs[media_id] = small
            try:
                apply(small)
            except RuntimeError:
                pass  # the chip went away (room switched) before the preview arrived

        self._run(work, done)

    def _load_thumb(self, bubble: Bubble, media_id: str) -> None:
        def work():
            data, mime = self.client.get_media(media_id)
            from waerhouse.ui.video_embed import is_video, playable_file, poster_png

            if data and is_video(data, mime):
                # Off the UI thread: write media_cache/<id>.mp4 and pull a poster frame.
                try:
                    path = playable_file(media_id, data, mime)
                except OSError:
                    return ("image", b"", mime)  # the cache could not be written (logged there): leave the bubble plain
                return ("video", path, poster_png(path))
            return ("image", data, mime)

        def done(payload):
            try:
                if payload[0] == "video":
                    bubble.set_video(payload[1], payload[2])
                else:
                    bubble.set_thumb(payload[1], payload[2])
            except RuntimeError:
                pass  # the bubble went away (room switched) before the media arrived

        self._run(work, done)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "main_tabs", None) and event.type() == QEvent.Type.Resize:
            drawer = getattr(self, "hero_drawer", None)
            if drawer is not None:
                drawer.place()
            eche = getattr(self, "eche_drawer", None)
            if eche is not None:
                eche.place()
        return super().eventFilter(watched, event)

    def _on_event(self, event: dict) -> None:
        kind = event.get("type")
        if kind in {"rooms_changed", "agents_changed"}:
            self.refresh()
            return
        if kind == "room_activity":
            self._apply_room_activity(str(event.get("room_id") or ""), str(event.get("state") or ""))
            return
        if kind == "delegation_done":
            self._notify_delegation(event)
            return
        if kind == "message_update":
            if str(event.get("room_id") or "") == self._room_id:
                self._message_update(event)
            return
        room_id = str(event.get("room_id") or "")
        hero_id = str((getattr(self, "_main_room", None) or {}).get("id") or "")
        eche_id = str((getattr(self, "_eche_room", None) or {}).get("id") or "")
        if room_id and eche_id and room_id == eche_id and room_id != hero_id:
            drawer = getattr(self, "eche_drawer", None)
            if drawer is not None:
                try:
                    drawer.take_event(event)
                except RuntimeError:
                    pass
            return
        if room_id and hero_id and room_id == hero_id:
            drawer = getattr(self, "hero_drawer", None)
            if drawer is not None:
                try:
                    drawer.take_event(event)
                except RuntimeError:
                    pass
            if kind == "activity":
                self._set_activity(str(event.get("agent_id") or ""), str(event.get("state") or ""))
            elif kind == "message":
                message = event.get("message") or {}
                speaker = str(message.get("speaker_id") or "")
                if message.get("role") == "agent" and (message.get("kind") or "chat") == "chat" and speaker:
                    self._set_activity(speaker, "")
                elif speaker and self._activity.get(speaker):
                    self._paint_activity(speaker)
            elif kind == "run_done":
                main_id = str(getattr(self, "_main_agent_id", "") or "")
                if main_id:
                    self._set_activity(main_id, "")
            elif kind == "error":
                self.status_label.setText("Something went wrong. Details in logs.")
            elif kind == "queue":
                self._show_queue(event.get("queue") or {})
            return
        if event.get("room_id") and event.get("room_id") != self._room_id and kind != "run_done":
            if kind != "error":
                return
        if kind == "media_deleted":
            self._media_deleted(str(event.get("media_id") or ""))
            return
        if kind == "message":
            self._add_message(event.get("message") or {})
        elif kind == "typing":
            return
        elif kind == "tool":
            return
        elif kind == "activity":
            self._set_activity(str(event.get("agent_id") or ""), str(event.get("state") or ""))
        elif kind == "run_done":
            self._typing.clear()
            for agent_id in list(self._activity):
                self._set_activity(agent_id, "")
        elif kind == "error":
            self.status_label.setText("Something went wrong. Details in logs.")
        elif kind == "queue":
            self._show_queue(event.get("queue") or {})

    def set_reply_target(self, message: dict) -> None:
        agent_id = (message or {}).get("speaker_id") or ""
        role = (message or {}).get("role") or ""
        if not agent_id and role != "user":
            return
        if agent_id == "user" or role == "user":
            self._reply_to = ""
            name = "You"
        else:
            self._reply_to = agent_id
            name = (message or {}).get("speaker_name") or "agent"
        self._reply_message_id = str((message or {}).get("id") or "")
        media_id = str((message or {}).get("media_id") or "")
        kind = str((message or {}).get("media_kind") or "")
        self._reply_media = media_id if media_id and kind in {"image", "video"} and not (message or {}).get("media_deleted") else ""
        self.reply_label.setProperty("agent_name", name)
        self.reply_thumb.clear()
        self.reply_thumb.setVisible(False)
        if self._reply_media:
            self.reply_label.setText(f"Replying to {name} \u2014 changes apply to this {'clip' if kind == 'video' else 'picture'}")
            target = self._reply_media

            def show(pix, wanted=target):
                if self.reply_media() == wanted:  # the target may have changed or been cleared meanwhile
                    self.reply_thumb.setPixmap(pix)
                    self.reply_thumb.setVisible(True)

            if self._media_ok:
                self._small_thumb(target, show)
        else:
            self.reply_label.setText(f"Replying to {name}")
        self.reply_label.setVisible(True)
        self.reply_clear.setVisible(True)
        self.composer.setFocus()

    def clear_reply_target(self) -> None:
        self._reply_to = ""
        self._reply_media = ""
        self._reply_message_id = ""
        self.reply_label.setText("")
        self.reply_label.setProperty("agent_name", "")
        self.reply_label.setVisible(False)
        self.reply_thumb.clear()
        self.reply_thumb.setVisible(False)
        self.reply_clear.setVisible(False)

    def reply_target(self) -> str:
        return getattr(self, "_reply_to", "")

    def reply_media(self) -> str:
        """The id of the picture or clip the reply is about ("" when it is a plain reply)."""
        return getattr(self, "_reply_media", "")

    def _set_activity(self, agent_id: str, state: str) -> None:
        if not agent_id:
            return
        from waerhouse.ui.activity import now

        state = str(state or "")
        previous = self._activity.get(agent_id) or ""
        if not state:
            self._activity.pop(agent_id, None)
            self._activity_since.pop(agent_id, None)
            self._activity_extra.pop(agent_id, None)
        else:
            self._activity[agent_id] = state
            if state != previous or agent_id not in self._activity_since:
                self._activity_since[agent_id] = now()
        self._paint_activity(agent_id)
        live = self._live(self._history)
        if live is not None and getattr(live, "agent_id", "") == agent_id:
            try:
                live.set_activity(state, refresh=state in {"", "thinking"})
            except Exception:
                pass

    def _activity_tip(self, agent_id: str) -> str:
        from waerhouse.ui.activity import tip

        state = self._activity.get(agent_id) or ""
        if not state:
            return ""
        return tip(state, self._activity_since.get(agent_id) or 0, extra=self._activity_extra.get(agent_id) or "")

    def _paint_activity(self, agent_id: str) -> None:
        state = self._activity.get(agent_id) or ""
        text = self._activity_tip(agent_id)
        for index in range(self.members.count()):
            item = self.members.item(index)
            if item is None or item.data(Qt.ItemDataRole.UserRole) != agent_id:
                continue
            slot = self.members.itemWidget(item)
            if slot is not None and hasattr(slot, "set_activity"):
                slot.set_activity(state, text)
        if agent_id and agent_id == str(getattr(self, "_main_agent_id", "") or ""):
            self._set_main_activity(state, text)
        latest = None
        for bubble in self.transcript.findChildren(Bubble):
            if getattr(bubble, "speaker_id", "") != agent_id:
                continue
            bubble.set_activity("", "")
            latest = bubble
        if latest is not None and state:
            latest.set_activity(state, text)

    def _agent_name(self, agent_id: str) -> str:
        for agent in self._agents:
            if str(agent.get("id") or "") == agent_id:
                return str(agent.get("name") or "")
        for bubble in self.transcript.findChildren(Bubble):
            if getattr(bubble, "speaker_id", "") == agent_id:
                return str(bubble.message.get("speaker_name") or "")
        return ""

    def _queue_jobs(self, snap) -> list:
        if not isinstance(snap, dict):
            return []
        if isinstance(snap.get("waiting_jobs"), list):
            return list(snap["waiting_jobs"])
        nested = snap.get("queue")
        if isinstance(nested, dict):
            if isinstance(nested.get("waiting_jobs"), list):
                return list(nested["waiting_jobs"])
            if isinstance(nested.get("waiting"), list):
                return list(nested["waiting"])
        waiting = snap.get("waiting")
        return list(waiting) if isinstance(waiting, list) else []

    def _apply_queue_extras(self, snap) -> None:
        by_name = {}
        for job in self._queue_jobs(snap):
            if not isinstance(job, dict):
                continue
            name = str(job.get("agent") or "")
            if name and job.get("swap"):
                by_name[name] = "a model swap comes first"
        for agent_id in list(self._activity):
            extra = by_name.get(self._agent_name(agent_id), "")
            if self._activity.get(agent_id) == "gpu_wait":
                self._activity_extra[agent_id] = extra
            self._paint_activity(agent_id)

    def _open_tool_history(self, agent_id: str, name: str) -> None:
        from waerhouse.ui.window_guard import raise_window

        live = self._live(self._history)
        if live is not None and getattr(live, "agent_id", "") == agent_id:
            raise_window(live)
            return
        if live is not None:
            live.close()
        dialog = ToolHistoryDialog(
            self.client, agent_id, name, activity=self._activity.get(agent_id) or "", parent=self,
        )
        dialog.show()
        self._history = dialog

    def _stop_run(self) -> None:
        room_id = self._room_id
        if not room_id:
            return
        for agent_id in list(self._activity):
            self._set_activity(agent_id, "")

        def work():
            return self.client.cancel(room_id)

        self._run(work, lambda _row: None)

    def _send(self) -> None:
        text = self.composer.toPlainText().strip()
        pending = list(self._pending) if self._media_ok else []
        if not self._media_ok:
            self._pending = []
            self._refresh_attachments()
        image = bool(pending)
        if not text and not image:
            return
        if not self._room_id:
            return
        room_id = self._room_id
        reply_to = self.reply_target()
        reply_media = self.reply_media()
        reply_message_id = getattr(self, "_reply_message_id", "")
        target = str(self.composer_target.currentData() or "")
        self.clear_reply_target()
        self.composer_target.blockSignals(True)
        self.composer_target.setCurrentIndex(max(0, self.composer_target.findData("")))
        self.composer_target.blockSignals(False)
        self.composer.clear()
        self._pending = []
        self._refresh_attachments()

        def work():
            import time

            images = [{"mime": p["mime"], "b64": base64.b64encode(p["raw"]).decode("ascii")} for p in pending] or None
            extra = {}
            if reply_media:
                extra["reply_media_id"] = reply_media
            if reply_message_id and not reply_media:
                extra["reply_message_id"] = reply_message_id
            if target:
                extra["target_agent_id"] = target
            result = self.client.post_message(room_id, text, images, reply_to=reply_to, **extra)
            run_id = (result or {}).get("run_id") or ""
            deadline = time.time() + 6
            rows = self.client.list_messages(room_id, limit=80)
            while time.time() < deadline:
                rows = self.client.list_messages(room_id, limit=80)
                if not run_id:
                    break
                if any(row.get("run_id") == run_id and row.get("role") == "agent" for row in rows):
                    break
                time.sleep(0.05)
            return rows

        def done(rows):
            if room_id != self._room_id:
                return
            for row in rows or []:
                self._add_message(row)

        self._run(work, done)

    def _attach(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        from waerhouse.ui import clipboard_media

        paths, _filt = QFileDialog.getOpenFileNames(
            self, "Attach pictures or clips", "",
            "Pictures and clips (*.png *.jpg *.jpeg *.gif *.webp *.mp4 *.m4v *.mov *.webm *.mkv)")
        items, problems = [], []
        for path in paths:
            item, problem = clipboard_media.item_from_file(path)
            (items.append(item) if item else problems.append(problem))
        self._add_pending(items, problems)

    def _add_pending(self, items: list, problems: list | None = None) -> None:
        """Attachments from the file dialog or Ctrl+V: kept (with a thumbnail and an x) until the message is sent."""
        from waerhouse.attachments import MAX_ATTACHMENTS

        problems = list(problems or [])
        if not self._media_ok:
            self.attach_label.setText("Attachments need an adult profile.")
            return
        for item in items:
            if len(self._pending) >= MAX_ATTACHMENTS:
                problems.append(f"At most {MAX_ATTACHMENTS} attachments per message.")
                break
            self._pending.append(item)
        self._refresh_attachments()
        if problems:
            self.attach_label.setText(problems[0])

    def _remove_pending(self, index: int) -> None:
        if 0 <= index < len(self._pending):
            del self._pending[index]
        self._refresh_attachments()

    def _refresh_attachments(self) -> None:
        """One chip per attachment: a thumbnail (a picture) or a tag (a clip), and an x that removes just that one."""
        while self.attach_row.count():
            widget = self.attach_row.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        for index, item in enumerate(self._pending):
            chip = QFrame()
            chip.setObjectName("attachChip")
            layout = QHBoxLayout(chip)
            layout.setContentsMargins(4, 4, 4, 4)
            layout.setSpacing(4)
            thumb = QLabel()
            thumb.setObjectName("attachThumb")
            thumb.setFixedSize(64, 64)
            thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if str(item.get("mime", "")).startswith("image"):
                pix = QPixmap()
                pix.loadFromData(item["raw"])
                if not pix.isNull():
                    thumb.setPixmap(pix.scaled(64, 64, Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))
            else:
                thumb.setText("\u25B6 clip")
            thumb.setToolTip(str(item.get("name") or ""))
            remove = QPushButton("\u00d7")
            remove.setObjectName("attachRemove")
            remove.setFixedWidth(24)
            remove.setToolTip("Remove")
            remove.clicked.connect(lambda _checked=False, i=index: self._remove_pending(i))
            layout.addWidget(thumb)
            layout.addWidget(remove, 0, Qt.AlignmentFlag.AlignTop)
            self.attach_row.addWidget(chip)
        self.attach_row.addStretch(1)
        self.attach_bar.setVisible(bool(self._pending))
        self.attach_label.setText(f"{len(self._pending)} attached" if self._pending else "")

    def _live(self, window):
        """`window` if it is still open, else None (a closed window is dropped so the next open makes a fresh one)."""
        if window is None:
            return None
        try:
            if window.isVisible():
                return window
            window.deleteLater()
        except RuntimeError:  # already deleted
            pass
        return None

    def open_agent(self, agent: dict | None) -> None:
        """One editor per agent: opening an agent that is already being edited raises that window instead (its unsaved
        edits stay). A new agent has no id yet, so "New agent" is one window of its own, and once it is saved it counts
        as that agent. Different agents can be edited side by side."""
        from waerhouse.ui.window_guard import raise_window

        self._editors = [e for e in (self._live(e) for e in self._editors) if e is not None]
        wanted = str((agent or {}).get("id") or "")
        for editor in self._editors:
            if str(editor.agent.get("id") or "") == wanted:
                raise_window(editor)
                self._editor = editor
                return
        editor = AgentEditor(self.client, agent, self, media_allowed=self._media_ok)
        editor.setObjectName("agentEditor")
        editor.saved.connect(self.refresh)
        editor.show()
        self._editors.append(editor)
        self._editor = editor

    def _edit_selected_agent(self, *_args) -> None:
        item = self.agent_list.currentItem()
        if item is None and self.agent_list.count():
            item = self.agent_list.item(0)
        if item is None:
            return
        self._navigate_to_agent(item.data(Qt.ItemDataRole.UserRole))

    def _new_agent_inline(self) -> None:
        self._navigate_to_agent(None, new=True)

    def _agent_changed(self, current, previous) -> None:
        if self._agent_nav_guard:
            return
        if current is None:
            return
        self._agent_nav_guard = True
        self.agent_list.setCurrentItem(previous)
        self._agent_nav_guard = False
        self._navigate_to_agent(current.data(Qt.ItemDataRole.UserRole))

    def _navigate_to_agent(self, agent_id, *, new: bool = False) -> None:
        """Show an agent, or a blank editor, asking first when the inline editor is dirty."""
        if not new:
            agent = next((row for row in self._agents if row.get("id") == agent_id), None)
            if agent is None or self._is_main_agent(agent):
                return

        def go() -> None:
            self._tab_guard = True
            self.main_tabs.setCurrentWidget(self.agents_page)
            self._tab_index = self.main_tabs.currentIndex()
            self._tab_guard = False
            self._agent_nav_guard = True
            if new:
                self.agent_list.setCurrentItem(None)
            else:
                self._select_agent(agent_id)
            self._agent_nav_guard = False
            if new:
                self._mount_agent_form(None, blank=True)
                return
            agent = next((row for row in self._agents if row.get("id") == agent_id), None)
            if agent is not None:
                self._mount_agent_form(agent)

        form = getattr(self, "_agent_form", None)
        if form is not None and not form._confirm_close():
            if form._leave_pending:
                form._hold_open = False

                def later(*_args) -> None:
                    try:
                        form.saved.disconnect(later)
                    except TypeError:
                        pass
                    if form._touched:
                        return
                    go()

                form.saved.connect(later)
            return
        if form is not None and form._discarded:
            form._touched = False
        go()

    def _mount_agent_form(self, agent, *, blank: bool = False) -> None:
        old = getattr(self, "_agent_form", None)
        if old is not None:
            old.blockSignals(True)
            old._cleanup()
            old.setParent(None)
            old.deleteLater()
        form = AgentForm(self.client, None if blank else agent, self.agent_host, media_allowed=self._media_ok)
        form.setObjectName("agentEditor")
        form.saved.connect(self.refresh)
        form.embedded_done.connect(lambda done=form: self._on_embedded_done(done))
        self._agent_host_layout.addWidget(form)
        self._agent_form = form
        self.agent_editor = form

    def _on_embedded_done(self, form) -> None:
        if getattr(self, "_agent_form", None) is not form:
            return
        form.setParent(None)
        form.deleteLater()
        self._agent_form = None
        self.agent_editor = None

    def _auto_select_agent(self) -> None:
        """Opening Agents with nothing shown picks the first agent, so the page is not a blank panel."""
        if getattr(self, "_agent_form", None) is not None:
            return
        if self.agent_list.currentItem() is not None:
            return
        if self.agent_list.count() == 0:
            return
        item = self.agent_list.item(0)
        agent_id = item.data(Qt.ItemDataRole.UserRole)
        agent = next((row for row in self._agents if row.get("id") == agent_id), None)
        if agent is None:
            return
        self._agent_nav_guard = True
        self.agent_list.setCurrentItem(item)
        self._agent_nav_guard = False
        self._mount_agent_form(agent)

    def _on_main_tab_changed(self, index: int) -> None:
        if self._tab_guard:
            return
        previous = getattr(self, "_tab_index", 0)
        agents_index = self.main_tabs.indexOf(self.agents_page)
        form = getattr(self, "_agent_form", None)
        leaving = previous == agents_index and index != agents_index
        if leaving and form is not None and form._touched:
            form._hold_open = True
            if not form._confirm_close():
                self._tab_guard = True
                self.main_tabs.setCurrentIndex(previous)
                self._tab_guard = False
                self._tab_index = previous
                if form._leave_pending:
                    def later(*_args) -> None:
                        try:
                            form.saved.disconnect(later)
                        except TypeError:
                            pass
                        if form._touched:
                            return
                        self._tab_guard = True
                        self.main_tabs.setCurrentIndex(index)
                        self._tab_index = index
                        self._tab_guard = False
                        self._sync_ask_hero()

                    form.saved.connect(later)
                else:
                    form._hold_open = False
                return
            if form._discarded:
                current = dict(form.agent or {})
                self._mount_agent_form(current if current.get("id") else None, blank=not current.get("id"))
            form._hold_open = False
        self._tab_index = index
        if self.main_tabs.currentWidget() is self.agents_page:
            self._auto_select_agent()
        self._sync_ask_hero()
        drawer = getattr(self, "hero_drawer", None)
        if drawer is not None:
            drawer.note_tab(self._tab_key())

    def _edit_member(self, item) -> None:
        if item is None:
            return
        agent_id = item.data(Qt.ItemDataRole.UserRole)
        if agent_id and str(agent_id) == str(getattr(self, "_main_agent_id", "") or ""):
            self._open_main_settings()
            return
        self._navigate_to_agent(agent_id)

    def _select_agent(self, agent_id) -> None:
        for index in range(self.agent_list.count()):
            item = self.agent_list.item(index)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == agent_id:
                self.agent_list.setCurrentItem(item)
                return

    def _set_room_panel(self, open_: bool) -> None:
        """Show or hide the room rail. Opening it gives it its usual width back if the splitter left it at zero."""
        self.room_panel.setVisible(open_)
        self.room_panel_toggle.setChecked(open_)
        self.room_panel_toggle.setText("Room ◂" if open_ else "Room ▸")
        splitter = getattr(self, "_chat_splitter", None)
        if open_ and splitter is not None:
            sizes = splitter.sizes()
            if len(sizes) == 3 and sizes[2] < ROOM_RAIL_WIDTH and sum(sizes) > ROOM_RAIL_WIDTH * 2:
                take = ROOM_RAIL_WIDTH - sizes[2]
                splitter.setSizes([sizes[0], max(sizes[1] - take, 0), ROOM_RAIL_WIDTH])

    def _toggle_room_panel(self) -> None:
        open_ = not self.room_panel.isVisible()
        self._set_room_panel(open_)
        if self._persist_ui:
            QSettings("Waerhouse", "Waerhouse").setValue(ROOM_RAIL_KEY, open_)

    def _open_agent_id(self, agent_id) -> None:
        agent = next((row for row in self._agents if row.get("id") == agent_id), None)
        if agent:
            self.open_agent(agent)

    def _fill_default_reply(self, room: dict, members: list[dict]) -> None:
        from waerhouse.delegation import is_eval_room, room_mode

        self.default_reply.blockSignals(True)
        self.default_reply.clear()
        self.default_reply.addItem("First agent replies", "first")
        self.default_reply.addItem("All agents reply", "all")
        self.default_reply.addItem("Nobody replies", "none")
        self.default_reply.addItem("Collaboration", "collab")
        if str((room or {}).get("kind") or "") != "dm":
            self.default_reply.addItem("Delegation", "delegation")
        note = ""
        enabled = True
        if is_eval_room(room):
            self.default_reply.addItem("Evaluation", "eval")
            index = self.default_reply.findData("eval")
            enabled = False
            note = self._delegation_reply_note(room, members, evaluation=True)
        elif room_mode(room) == "delegation":
            index = self.default_reply.findData("delegation")
            note = self._delegation_reply_note(room, members, evaluation=False)
        else:
            wanted = str((room or {}).get("default_reply") or "first")
            index = self.default_reply.findData(wanted)
            if index < 0:
                agent = next((row for row in members if str(row.get("id") or "") == wanted), None)
                if agent is None:
                    agent = next((row for row in self._agents if str(row.get("id") or "") == wanted), None)
                name = str((agent or {}).get("name") or wanted or "Agent")
                note = f"Saved as: {name} replies — pick a mode to change"
                index = 0
        self.default_reply.setCurrentIndex(index if index >= 0 else 0)
        self.default_reply.setEnabled(enabled)
        self.default_reply.blockSignals(False)
        self.default_reply_note.setText(note)
        self.default_reply_note.setVisible(bool(note))

    def _delegation_reply_note(self, room: dict, members: list[dict], *, evaluation: bool) -> str:
        cfg = (room or {}).get("delegation") or {}
        names = {str(a.get("id") or ""): str(a.get("name") or "Agent") for a in (members or []) + self._agents}
        kind = "Evaluation chat" if evaluation else "Delegation chat"
        try:
            rounds = int(cfg.get("max_rounds") or 5)
        except (TypeError, ValueError):
            rounds = 5
        return (f"{kind}: {names.get(str(cfg.get('worker_id') or ''), 'Worker')} works, "
                f"{names.get(str(cfg.get('delegator_id') or ''), 'Delegator')} reviews, "
                f"up to {rounds} rounds. "
                + ("Describe the task and it starts." if cfg.get("auto_brief")
                   else "Your message starts a run."))

    def _shown_members(self, room: dict) -> list[dict]:
        ids = [str(item) for item in ((room or {}).get("member_ids") or [])]
        by_id = {str(agent.get("id") or ""): agent for agent in self._agents}
        return [by_id[item] for item in ids if item in by_id]

    def _fill_composer_target(self, room: dict, members: list[dict], *, reset: bool) -> None:
        """Who answers this one message. Hidden in a DM and when fewer than two members are enabled."""
        previous = "" if reset else str(self.composer_target.currentData() or "")
        enabled = [agent for agent in members if agent.get("enabled", True) is not False]
        show = str(room.get("kind") or "") != "dm" and len(enabled) >= 2
        self.composer_target.blockSignals(True)
        self.composer_target.clear()
        self.composer_target.addItem("Room default", "")
        for agent in enabled:
            name = str(agent.get("name") or "Agent")
            model = str(agent.get("model") or "")
            self.composer_target.addItem(QIcon(self._badge(agent, 16)), f"{name} · {model}", agent.get("id"))
        index = self.composer_target.findData(previous) if previous else 0
        self.composer_target.setCurrentIndex(index if index >= 0 else 0)
        self.composer_target.blockSignals(False)
        self.composer_target.setVisible(show)
        self.composer_target_label.setVisible(show)

    def _save_default_reply(self, _index: int = 0) -> None:
        room_id = self._room_id
        value = self.default_reply.currentData() or "first"
        if value in {"first", "all", "none", "collab"}:
            self.default_reply_note.setText("")
            self.default_reply_note.setVisible(False)
        if not room_id:
            return
        room = self._room_of(room_id) or {}
        if value == "eval":
            self._fill_default_reply(room, self._shown_members(room))
            return
        fields: dict = {}
        if value == "delegation":
            if str(room.get("kind") or "") == "dm" or str(room.get("mode") or "") == "eval":
                self._fill_default_reply(room, self._shown_members(room))
                return
            cfg = room.get("delegation") if isinstance(room.get("delegation"), dict) else {}
            if not str(cfg.get("delegator_id") or "").strip():
                from waerhouse.ui.new_chat import DelegationSwitchDialog

                dialog = DelegationSwitchDialog(
                    self._agents, [str(item) for item in (room.get("member_ids") or [])], self,
                    worker_id=str(cfg.get("worker_id") or ""), rounds=cfg.get("max_rounds"),
                )
                self._delegation_switch_dialog = dialog
                if not self._exec_dialog(dialog):
                    self._fill_default_reply(room, self._shown_members(room))
                    return
                try:
                    clean = dialog.config()
                except ValueError as exc:
                    self.status_label.setText(str(exc))
                    self._fill_default_reply(room, self._shown_members(room))
                    return
                fields = {"mode": "delegation", "delegation": clean}
            else:
                fields = {"mode": "delegation"}
        else:
            fields = {"default_reply": value}
            if str(room.get("mode") or "") == "delegation":
                fields["mode"] = ""
        for stored in self._rooms:
            if stored.get("id") == room_id:
                stored.update(fields)
                break

        def work():
            return self.client.update_room(room_id, **fields)

        self._run(work, lambda row: self._after_reply_mode(room_id, row))

    def _after_reply_mode(self, room_id: str, row) -> None:
        if not isinstance(row, dict):
            return
        current = self._room_of(room_id) or {}
        merged = dict(current)
        merged.update(row)
        for index, room in enumerate(self._rooms):
            if room.get("id") == room_id:
                self._rooms[index] = merged
                break
        if self._room_id == room_id:
            self._fill_default_reply(merged, self._shown_members(merged))

    def _stop_from_block(self, bubble) -> None:
        """The Stop button on the brief block: the same as the room's Stop button."""
        self._stop_run()

    def _open_providers(self) -> None:
        self.show_providers_tab()

    def _open_settings(self) -> None:
        """Settings (the model manager is part of it): one window, raised if it is already open."""
        from waerhouse.ui.window_guard import raise_window

        self._settings = self._live(self._settings)
        if self._settings is not None:
            raise_window(self._settings)
            return
        dialog = SettingsDialog(self.client, self)
        dialog.changed.connect(self._after_settings)
        if getattr(self, "mobile", None) is not None:
            dialog.attach_mobile(self.mobile)
        dialog.show()
        self._settings = dialog

    def _after_settings(self) -> None:
        def work():
            settings = {}
            if callable(getattr(self.client, "get_settings", None)):
                settings = self.client.get_settings() or {}
            return {"profile": self.client.get_profile(), "settings": settings}

        def done(payload):
            payload = payload or {}
            profile = payload.get("profile")
            self._media_ok = bool((profile or {}).get("is_adult"))
            self.attach.setVisible(self._media_ok)
            self._close_to_tray = bool((payload.get("settings") or {}).get("close_to_tray"))
            self.refresh()

        self._run(work, done)

    def _new_room(self, _checked: bool = False) -> None:
        """A new room is a plain chat: ask for the name and make it. Delegation is a mode you switch to later;
        evaluation chats are made from the Lab's Training card."""
        name, ok = QInputDialog.getText(self, "New room", "Room name")
        if not ok:
            return
        name = (name or "").strip() or "Room"

        def work():
            return self.client.create_room(name)

        self._run(work, lambda _room: self.refresh())

    def _exec_dialog(self, dialog) -> bool:
        return dialog.exec() == dialog.DialogCode.Accepted

    def start_training(self, worker_id: str, evaluator_id: str, goal: str, *, max_rounds: int = 5,
                       dataset: str = "", workspace: str = "", done=None) -> None:
        """Lab Training Start: the host makes the locked evaluation chat and starts the run. No dialog.

        done(result_or_None, error_text) is called on the UI thread."""

        def work():
            return self.client.start_training(worker_id, evaluator_id, goal, max_rounds=max_rounds,
                                              dataset=dataset, workspace=workspace)

        def finished(row):
            self.refresh()
            if callable(done):
                done(row, "")

        def failed(message):
            if callable(done):
                done(None, str(message))

        self._run(work, finished, failed)

    def open_room(self, room_id: str) -> bool:
        """Jump to a chat: the Chat tab, with that room selected."""
        for index, room in enumerate(self._rooms):
            if room.get("id") == room_id:
                self.main_tabs.setCurrentIndex(0)
                self.room_list.setCurrentRow(index)
                return True
        return False

    def _room_of(self, room_id: str) -> dict | None:
        return next((room for room in self._rooms if room.get("id") == room_id), None)

    def _rate(self, bubble, rating: str) -> None:
        room_id = str(bubble.message.get("room_id") or self._room_id)
        message_id = str(bubble.message.get("id") or "")
        if not room_id or not message_id:
            return
        bubble.set_rating(rating)

        def work():
            return self.client.rate_message(room_id, message_id, rating)

        self._run(work, lambda _result: None)

    def _notify_delegation(self, event: dict) -> None:
        """A delegation run finished: the tray message (the Hero chat line comes from the host)."""
        text = str(event.get("text") or "A delegation run finished.")
        self.status_label.setText(text)
        tray = getattr(self, "_tray", None)
        if tray is None:
            return
        try:
            from PySide6.QtWidgets import QSystemTrayIcon

            tray.showMessage("Waerhouse · Delegation", text, QSystemTrayIcon.MessageIcon.Information, 8000)
        except Exception:
            pass

    def _message_update(self, event: dict) -> None:
        fields = event.get("fields") or {}
        message_id = str(event.get("message_id") or "")
        for bubble in self.transcript.findChildren(Bubble):
            if bubble.message_id == message_id:
                bubble.message.update(fields)
                if "brief_block" in fields:
                    bubble.apply_brief_block(fields.get("brief_block") or {})
                bubble.set_rating(str(bubble.message.get("rating") or ""), bubble.message.get("eval_verdict"))

    def _show_queue(self, snap: dict) -> None:
        self._keep_bottom(lambda: self._show_queue_rows(snap))
        self._apply_queue_extras(snap)

    def _show_queue_rows(self, snap: dict) -> None:
        running = (snap or {}).get("running")
        waiting = list((snap or {}).get("waiting") or [])
        downloads = list((snap or {}).get("downloads") or [])
        while self.queue_actions_layout.count():
            item = self.queue_actions_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        if not running and not waiting and not downloads:
            self.queue_label.setText("")
            self.queue_label.setVisible(False)
            self.queue_actions.setVisible(False)
            return
        lines = []
        jobs = []
        for item in downloads:
            lines.append(f"{item.get('label') or 'Downloading'}: {item.get('progress') or 'starting'}")
            jobs.append({"id": item.get("id"), "agent": "download", "step": item.get("kind") or "model"})
        if running:
            lines.append(_queue_line("Running", running))
            jobs.append(running)
        for item in waiting:
            lines.append(_queue_line("Waiting", item))
            jobs.append(item)
        self.queue_label.setText("\n".join(lines))
        self.queue_label.setVisible(True)
        for job in jobs:
            job_id = job.get("id") or ""
            if not job_id:
                continue
            button = QPushButton(f"Cancel {job.get('agent') or 'local'} · {job.get('step') or 'job'}")
            button.setObjectName("queueCancel")
            button.clicked.connect(lambda _checked=False, jid=job_id: self._cancel_queue_job(jid))
            self.queue_actions_layout.addWidget(button)
        self.queue_actions_layout.addStretch(1)
        self.queue_actions.setVisible(True)

    def _cancel_queue_job(self, job_id: str) -> None:
        self._run(lambda: self.client.cancel_queue_job(job_id), lambda _result: None)

    def _agent_context_menu(self, item):
        if item is None:
            return None
        menu = QMenu(self.agent_list)
        menu.addAction("Edit", lambda: self._edit_agent_item(item))
        menu.addAction("Delete", lambda: self._delete_agent_item(item))
        return menu

    def _room_context_menu(self, item):
        if item is None:
            return None
        menu = QMenu(self.room_list)
        menu.addAction("Rename", self._rename_room)
        menu.addAction("Delete", self._delete_current_room)
        return menu

    def _agent_menu(self, pos) -> None:
        item = self.agent_list.itemAt(pos)
        menu = self._agent_context_menu(item)
        if menu is None:
            return
        menu.exec(self.agent_list.mapToGlobal(pos))

    def _room_menu(self, pos) -> None:
        item = self.room_list.itemAt(pos)
        if item is None:
            return
        self.room_list.setCurrentRow(self.room_list.row(item))
        menu = self._room_context_menu(item)
        if menu is None:
            return
        menu.exec(self.room_list.mapToGlobal(pos))

    def _edit_agent_item(self, item) -> None:
        agent_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else ""
        if agent_id:
            self._navigate_to_agent(agent_id)

    def _delete_agent_item(self, item) -> None:
        agent_id = item.data(Qt.ItemDataRole.UserRole) if item is not None else ""
        agent = next((row for row in self._agents if row.get("id") == agent_id), None)
        if agent:
            self._delete_agent(agent)

    def _delete_agent(self, agent: dict) -> None:
        agent_id = (agent or {}).get("id") or ""
        if not agent_id:
            return
        name = (agent or {}).get("name") or "agent"
        answer = QMessageBox.question(
            self,
            "Delete agent",
            f"Delete agent {name}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        def work():
            return self.client.delete_agent(agent_id)

        self._run(work, lambda _row: self.refresh())

    def _delete_current_room(self) -> None:
        if self._is_main_room(getattr(self, "_main_room", None)) and self._room_id == (self._main_room or {}).get("id"):
            return
        room_id = self._room_id
        if not room_id:
            return
        name = self.room_name.text() or "chat"
        answer = QMessageBox.question(
            self,
            "Delete chat",
            f"Delete chat {name} and its messages?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        def work():
            return self.client.delete_room(room_id)

        def done(_row):
            self._room_id = ""
            self.refresh()

        self._run(work, done)

    def _rename_room(self) -> None:
        if self._is_main_room(getattr(self, "_main_room", None)) and self._room_id == (self._main_room or {}).get("id"):
            return
        if not self._room_id:
            return
        name, ok = QInputDialog.getText(self, "Rename room", "Room name", text=self.room_name.text())
        if not ok:
            return
        room_id = self._room_id

        def work():
            return self.client.update_room(room_id, name=(name or "").strip() or "Room")

        self._run(work, lambda _room: self.refresh())

    def _add_member(self) -> None:
        agent_id = self.member_add.currentData()
        if not agent_id or not self._room_id:
            return
        room_id = self._room_id

        def work():
            return self.client.add_member(room_id, agent_id)

        self._run(work, lambda _room: self.refresh())

    def _remove_member(self) -> None:
        item = self.members.currentItem()
        if item is None or not self._room_id:
            return
        agent_id = item.data(Qt.ItemDataRole.UserRole)
        room_id = self._room_id

        def work():
            return self.client.remove_member(room_id, agent_id)

        self._run(work, lambda _room: self.refresh())

    def _boot(self) -> None:
        def work():
            return self.client.get_profile()

        self._run(work, self._after_profile)

    def _after_profile(self, profile) -> None:
        if self._exit_requested:
            return
        if not profile or not profile.get("onboarded"):
            self._open_onboarding()
            return
        self._enter(profile)

    def _open_onboarding(self) -> None:
        if self._onboarding is not None and self._onboarding.isVisible():
            self._onboarding.raise_()
            self._onboarding.activateWindow()
            return
        dialog = OnboardingDialog(self.client, self)
        self._onboarding = dialog
        dialog.accepted.connect(self._onboarding_accepted)
        dialog.rejected.connect(self._onboarding_rejected)
        dialog.open()

    def _onboarding_rejected(self) -> None:
        if self._booted or self._exit_requested:
            return
        self._exit_requested = True
        self.close()

    def _onboarding_accepted(self) -> None:
        if self._exit_requested:
            return

        def work():
            return self.client.get_profile()

        self._run(work, self._enter)

    def _enter(self, profile) -> None:
        if self._exit_requested:
            return
        self._booted = True
        for binder in (getattr(self, "models_binder", None), getattr(self, "settings_binder", None)):
            if binder is not None:
                binder._load()
        self._media_ok = bool((profile or {}).get("is_adult"))
        self.attach.setVisible(self._media_ok)
        if self._events is None:
            self._events = EventThread(self.client, self._stop)
            self._events.got.connect(self._on_event)
            self._events.start()
        if not self._status_timer.isActive():
            self._status_timer.start()
            QTimer.singleShot(0, self._poll_status)
        self.refresh()
        self._offer_bootstrap()
        if getattr(self, "_persist_ui", False) or getattr(self, "app_host", None) is not None:
            self.start_update_checks()

    def _offer_bootstrap(self) -> None:
        """After onboarding, offer Hero a GGUF when the runtime has no model yet."""
        if self._exit_requested or getattr(self, "_bootstrap_offered", False):
            return
        self._bootstrap_offered = True

        def work():
            try:
                from waerhouse.ui.bootstrap_card import should_show

                settings = dict(self.client.get_settings() or {})
                agents = list(self.client.list_agents() or [])
                providers = list(self.client.list_providers() or [])
                return {"show": should_show(settings, agents, providers)}
            except Exception:
                return {"show": False}

        def done(payload):
            if self._exit_requested:
                return
            try:
                if not (payload or {}).get("show"):
                    return
                from waerhouse.ui.bootstrap_card import BootstrapCard

                card = BootstrapCard(self.client, self)
                self._bootstrap = card
                card.show()
            except RuntimeError:
                return

        self._run(work, done, failed=lambda _message: None)

    def _run(self, fn, callback, failed=None) -> None:
        thread = CallThread(fn)
        self._threads.append(thread)

        def finish(payload):
            callback(payload)

        thread.done.connect(finish)
        thread.failed.connect(failed if callable(failed) else self._on_fail)
        thread.start()

    def _on_fail(self, message: str) -> None:
        text = str(message or "").strip().splitlines()[0] if message else ""
        if not text or len(text) > 180 or "Traceback" in text:
            text = "Something went wrong. Details in logs."
        elif "details in logs" not in text.lower():
            text = text.rstrip(".") + ". Details in logs."
        self.status_label.setText(text)

    def closeEvent(self, event) -> None:
        if (
            not self._quitting
            and not self._exit_requested
            and self._tray_active()
            and self._close_to_tray
        ):
            event.ignore()
            self.hide_to_tray()
            return
        self._quitting = True
        self._exit_requested = True
        self._stop_host()
        card = getattr(self, "cloud_keys", None)
        if card is not None:
            card._closing = True
        runtime = getattr(self, "runtime_page", None)
        if runtime is not None:
            runtime._closing = True
        boot = getattr(self, "_bootstrap", None)
        if boot is not None:
            boot._closing = True
        drawer = getattr(self, "hero_drawer", None)
        if drawer is not None:
            drawer._closing = True
        eche_drawer = getattr(self, "eche_drawer", None)
        if eche_drawer is not None:
            eche_drawer._closing = True
        self._save_dock()
        self._stop.set()
        if self._onboarding is not None:
            self._onboarding.close()
        if self._events is not None:
            self._events.wait(2000)
        self._status_timer.stop()
        if self._status_thread is not None:
            self._status_thread.wait(2000)
        for thread in list(self._threads):
            thread.wait(2000)
        if card is not None:
            for thread in list(getattr(card, "_threads", ())):
                thread.wait(1500)
        if runtime is not None:
            for thread in list(getattr(runtime, "_threads", ())):
                thread.wait(1500)
        if boot is not None:
            try:
                boot.close()
            except RuntimeError:
                pass
            for thread in list(getattr(boot, "_threads", ())):
                thread.wait(1500)
        for dialog in (*self._editors, self._providers, self._settings, getattr(self, "models_binder", None),
                       getattr(self, "settings_binder", None), getattr(self, "providers_page", None)):
            if dialog is not None:
                try:
                    getattr(dialog, "discard_and_close", dialog.close)()  # quitting: no "unsaved changes" question
                except RuntimeError:
                    pass
        form = getattr(self, "_agent_form", None)
        if form is not None:
            form._touched = False
            form._cleanup()
        pop = getattr(getattr(self, "eche_panel", None), "_feed_pop", None)
        if pop is not None:
            pop.close()
        self._close_media_browser()
        for video in self.transcript.findChildren(QWidget, "videoEmbed"):
            video.stop()
        from waerhouse.ui.video_embed import clear_cache

        clear_cache()  # the decoded/playable copies of this session's videos are burned on exit
        super().closeEvent(event)
        if self._quitting:
            self._request_app_quit()

    def changeEvent(self, event) -> None:
        # Minimize stays on the taskbar. Only the tray button (and close-to-tray, if on) hide the window.
        if event.type() == QEvent.Type.WindowStateChange:
            bar = getattr(self, "title_bar", None)
            if bar is not None:
                bar.sync_max_button()
        super().changeEvent(event)

    def _tray_active(self) -> bool:
        return self._tray is not None or bool(self._tray_installed)

    def _ordered_rooms(self, rooms: list) -> list:
        def rank(room: dict) -> int:
            name = str(room.get("name") or "")
            main = str(room.get("kind") or "") == "dm" and name in {"Main", "Hero"}
            return 0 if main else 1

        return sorted(list(rooms or []), key=rank)

    def _decorate_room_item(self, item, room: dict) -> None:
        """The setup (or working) glyph next to the chat name, kept in sync with the persisted room activity."""
        from waerhouse import delegation
        from waerhouse.rooms import activity_icon
        from waerhouse.ui.workspace_bar import room_marker

        locked = room.get("sandbox_locked") is not False
        state = delegation.room_activity(room)
        glyph = activity_icon(state) if state == "setup" else ""
        name = str(room.get("name") or "Room")
        item.setText(room_marker(locked) + ((glyph + " ") if glyph else "") + name)
        if state == "setup":
            item.setToolTip(delegation.setup_status_text(room))
        elif delegation.is_eval_room(room):
            item.setToolTip("Evaluation chat")
        elif delegation.is_delegation_room(room):
            item.setToolTip("Delegation chat")

    def _show_setup_status(self, room: dict | None = None) -> None:
        label = getattr(self, "setup_status", None)
        if label is None:
            return
        from waerhouse import delegation

        room = room if isinstance(room, dict) else (self._room_of(self._room_id) or {})
        if str(room.get("id") or "") != str(self._room_id or "") or delegation.room_activity(room) != "setup":
            label.setVisible(False)
            label.setText("")
            return
        label.setText(delegation.setup_status_text(room))
        label.setVisible(True)

    def _apply_room_activity(self, room_id: str, state: str) -> None:
        """A room_activity event: keep the stored row, the list glyph and the chat status line in sync."""
        if not room_id:
            return
        from waerhouse import delegation

        clean = delegation.room_activity({"activity": state})
        for collection in (self._rooms, [self._main_room] if getattr(self, "_main_room", None) else []):
            for room in collection:
                if room and room.get("id") == room_id:
                    room["activity"] = clean
                    break
        for index, room in enumerate(self._rooms):
            if room.get("id") == room_id:
                item = self.room_list.item(index)
                if item is not None:
                    self._decorate_room_item(item, room)
                break
        if room_id == self._room_id:
            current = dict(self._room_of(room_id) or {"id": room_id})
            current["activity"] = clean
            self._show_setup_status(current)

    def _show_workspace(self, room: dict) -> None:
        bar = getattr(self, "workspace_bar", None)
        if bar is None:
            return
        raw = str(room.get("workspace") or "").strip()
        shown = raw or f"workspaces/rooms/{room.get('id') or ''}"
        bar.set_path(shown)
        bar.set_locked(room.get("sandbox_locked") is not False)

    def _browse_workspace(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        if not self._room_id:
            return
        picked = QFileDialog.getExistingDirectory(self, "Workspace", "")
        if not picked:
            return
        room_id = self._room_id
        self._run(lambda: self.client.update_room(room_id, workspace=picked), self._workspace_saved)

    def _reset_workspace(self) -> None:
        if not self._room_id:
            return
        room_id = self._room_id
        self._run(lambda: self.client.update_room(room_id, workspace=""), self._workspace_saved)

    def _toggle_sandbox(self, locked: bool) -> None:
        if not self._room_id:
            return
        room_id = self._room_id
        self._run(lambda: self.client.update_room(room_id, sandbox_locked=bool(locked)), self._workspace_saved)

    def _workspace_saved(self, room: dict) -> None:
        if not isinstance(room, dict):
            return
        if self._is_main_room(room):
            self._main_room = room
        for index, current in enumerate(self._rooms):
            if current.get("id") == room.get("id"):
                self._rooms[index] = room
                break
        if room.get("id") == self._room_id:
            self._show_workspace(room)

    def open_eche_settings(self) -> None:
        self.show_eche_tab()

    def bring_to_front(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def setWindowTitle(self, title: str) -> None:  # noqa: N802 - Qt API
        super().setWindowTitle(title)
        bar = getattr(self, "title_bar", None)
        if bar is not None:
            bar.set_title(title)

    def hide_to_tray(self) -> None:
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.hide()
        self._maybe_tray_hint()
        self._save_dock()

    def toggle_eche_from_tray(self, action) -> None:
        host = getattr(self, "app_host", None)
        running = bool(getattr(getattr(host, "eche", None), "running", False))

        def work():
            if running:
                return self.client.eche_stop()
            return self.client.eche_start()

        def done(row):
            from waerhouse.ui.tray import set_eche_action

            set_eche_action(action, bool((row or {}).get("running")))
            self._paint_tray({})

        self._run(work, done)

    def quit_from_tray(self) -> None:
        self._quitting = True
        self.close()

    def restart_from_tray(self) -> None:
        """Start a hidden replacement, then stop this process and the children it recorded.

        The replacement waits until this pid exits, so it does not open a second copy.
        It is not part of this process tree: quitting does not kill it.
        """
        import os

        from waerhouse.desktop_boot import spawn_app

        try:
            spawn_app(replace_pid=os.getpid())
        except Exception:
            tray = self._tray
            if tray is not None:
                from PySide6.QtWidgets import QSystemTrayIcon

                tray.showMessage(
                    "Waerhouse",
                    "Could not restart. Details are in the logs folder.",
                    QSystemTrayIcon.MessageIcon.Warning,
                    4000,
                )
            return
        self.quit_from_tray()

    def open_logs_folder(self) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from waerhouse.paths import data_dir

        folder = data_dir() / "logs"
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def set_start_at_login(self, enabled: bool) -> None:
        from waerhouse.desktop_boot import set_autostart

        ok = False
        try:
            ok = bool(set_autostart(bool(enabled)))
        except Exception:
            ok = False
        action = getattr(self, "_tray_login_action", None)
        if action is not None and not ok:
            action.setChecked(False)

    def _stop_host(self) -> None:
        """Stop the Eche backend this app started, our llama-servers, and the GPU lease."""
        host = getattr(self, "app_host", None)
        stop = getattr(host, "stop", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass

    def _request_app_quit(self) -> None:
        """The real app stays up after the last window because the tray owns the process.
        Tests share one QApplication, so they only close the window."""
        import os

        if os.environ.get("PYTEST_CURRENT_TEST"):
            return
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def _maybe_tray_hint(self) -> None:
        if self._tray_hint_done or self._tray_hint_shown:
            self._tray_hint_done = True
            return
        self._tray_hint_done = True
        self._tray_hint_shown = True
        tray = self._tray
        from PySide6.QtWidgets import QSystemTrayIcon

        if tray is None or not QSystemTrayIcon.isSystemTrayAvailable():
            return
        tray.showMessage("Waerhouse", "Waerhouse is still running", QSystemTrayIcon.MessageIcon.Information, 4000)
        try:
            self.client.update_settings(tray_hint_shown=True)
        except Exception:
            pass

    def _load_tray_prefs(self) -> None:
        if not callable(getattr(self.client, "get_settings", None)):
            return

        def work():
            return self.client.get_settings()

        def done(settings):
            settings = settings or {}
            self._close_to_tray = bool(settings.get("close_to_tray"))
            self._tray_hint_shown = bool(settings.get("tray_hint_shown"))
            main_id = str(settings.get("main_agent_id") or "")
            if main_id:
                self._main_agent_id = main_id

        self._run(work, done)

    def _paint_tray(self, snap) -> None:
        tray = self._tray
        if tray is None:
            return
        host = getattr(self, "app_host", None)
        eche_on = bool(getattr(getattr(host, "eche", None), "running", False))
        queue = (snap or {}).get("queue") if isinstance(snap, dict) else None
        run_on = bool((queue or {}).get("running")) or any(self._activity.values())
        if eche_on:
            tray.setToolTip("Eche is running")
        elif run_on:
            tray.setToolTip("A run is active")
        else:
            tray.setToolTip("Waerhouse")
        action = getattr(self, "_tray_eche_action", None)
        if action is not None:
            from waerhouse.ui.tray import set_eche_action

            set_eche_action(action, eche_on)

    def start_update_checks(self) -> None:
        if not hasattr(self, "update_banner"):
            return
        if not self._update_timer.isActive():
            self._update_timer.start()
        self._poll_app_update()

    def _poll_app_update(self) -> None:
        def work():
            return self.client.app_update()

        def done(state):
            if hasattr(self, "update_banner"):
                self.update_banner.apply_state(state if isinstance(state, dict) else {})

        self._run(work, done)

    def _start_app_update(self) -> None:
        state = self.update_banner.current_state() if hasattr(self, "update_banner") else {}
        if state.get("busy"):
            self.update_banner.apply_state({
                **state,
                "show": True,
                "message": "A job is running. Wait until it finishes, then update.",
            })
            return

        def work():
            return self.client.start_app_update()

        def done(job):
            self._poll_app_update()

        def fail(exc):
            message = str(exc)
            if hasattr(self, "update_banner"):
                current = self.update_banner.current_state()
                current["show"] = True
                current["message"] = message.split(": ", 1)[-1] if message else "The update failed."
                self.update_banner.apply_state(current)

        self._run(work, done, failed=fail)

    def _rollback_app_update(self) -> None:
        def work():
            return self.client.rollback_app_update()

        self._run(work, lambda _result: self._poll_app_update())

    def _dismiss_app_update(self) -> None:
        def work():
            return self.client.dismiss_app_update()

        self._run(work, lambda state: self.update_banner.apply_state(state if isinstance(state, dict) else {}))

    def restore_dock(self) -> None:
        if not self._persist_ui:
            return
        settings = QSettings("Waerhouse", "Waerhouse")
        state = settings.value("mainState")
        if state:
            self.restoreState(state)
        # A new key: the old "roomPanelOpen" defaulted to closed and still says False on PCs that never opened the
        # rail, which is how the members / add / remove / reply-mode pane went missing. It is ignored now.
        raw = settings.value(ROOM_RAIL_KEY, True)
        open_ = raw is True or str(raw).lower() in {"true", "1"}
        self._set_room_panel(open_)

    def _save_dock(self) -> None:
        if not self._persist_ui:
            return
        settings = QSettings("Waerhouse", "Waerhouse")
        settings.setValue("mainState", self.saveState())
        settings.setValue(ROOM_RAIL_KEY, self.room_panel.isVisible())
