"""Delegation and evaluation chats in the desktop UI: beaker, thumbs, tray note, Lab datasets. Offscreen."""

from __future__ import annotations

from PySide6.QtWidgets import QPushButton

from waerhouse.lab import datasets
from waerhouse.ui.main_window import ROOM_EVAL_ROLE, MainWindow
from tests.test_tabbed_ui import _Quiet, _settle

AGENTS = [
    {"id": "w", "name": "Wren", "model": "gemma-4", "provider_id": "local"},
    {"id": "twin", "name": "Twin", "model": "gemma-4", "provider_id": "local"},
    {"id": "d", "name": "Dell", "model": "grok-4", "provider_id": "xai"},
]
CFG = {"worker_id": "w", "delegator_id": "d", "max_rounds": 5, "brief": {"goal": "g", "acceptance": ["a"]}}


class Client(_Quiet):
    def __init__(self):
        super().__init__()
        self.rated = []
        self.made = []

    def rate_message(self, room_id, message_id, rating):
        self.rated.append((room_id, message_id, rating))
        return {"rating": rating}

    def create_room(self, name, member_ids=None, **extra):
        self.made.append((name, member_ids, extra))
        return {"id": "new"}


def _window(qtbot, client=None):
    window = MainWindow(client or Client())
    qtbot.addWidget(window)
    window.show()
    return window


def _lists(window):
    window._apply_lists({
        "agents": AGENTS,
        "rooms": [
            {"id": "plain", "name": "Plain", "member_ids": ["w", "d"]},
            {"id": "dg", "name": "Deleg", "member_ids": ["w", "d"], "mode": "delegation", "delegation": CFG},
            {"id": "ev", "name": "Evals", "member_ids": ["w", "d"], "mode": "eval", "delegation": CFG},
        ],
    })


def test_beaker_marks_only_evaluation_chats(qtbot):
    window = _window(qtbot)
    _lists(window)
    flags = {window.room_list.item(i).text().strip()[-6:]: bool(window.room_list.item(i).data(ROOM_EVAL_ROLE))
             for i in range(window.room_list.count())}
    names = [window.room_list.item(i).text() for i in range(window.room_list.count())]
    beakered = [n for n, i in zip(names, range(len(names))) if window.room_list.item(i).data(ROOM_EVAL_ROLE)]
    assert len(beakered) == 1 and beakered[0].endswith("Evals")
    ev = next(window.room_list.item(i) for i in range(window.room_list.count())
              if window.room_list.item(i).text().endswith("Evals"))
    assert not ev.icon().isNull() and ev.toolTip() == "Evaluation chat"
    assert flags
    _settle(window)


def _bubbles(window):
    from waerhouse.ui.main_window import Bubble

    return {b.message_id: b for b in window.transcript.findChildren(Bubble)}


def test_thumbs_only_on_worker_replies_in_eval_chats(qtbot):
    client = Client()
    window = _window(qtbot, client)
    _lists(window)
    for room_id in ("plain", "dg", "ev"):
        window._room_id = room_id
        window._add_message({"id": f"{room_id}-w", "room_id": room_id, "role": "agent", "speaker_id": "w",
                             "speaker_name": "Wren", "text": "work", "kind": "chat"})
        window._add_message({"id": f"{room_id}-d", "room_id": room_id, "role": "agent", "speaker_id": "d",
                             "speaker_name": "Dell", "text": "review", "kind": "chat"})
        window._add_message({"id": f"{room_id}-u", "room_id": room_id, "role": "user", "speaker_id": "user",
                             "speaker_name": "You", "text": "hi", "kind": "chat"})
    bubbles = _bubbles(window)
    with_thumbs = {mid for mid, b in bubbles.items() if b.findChild(QPushButton, "thumbUp") is not None}
    assert with_thumbs == {"ev-w"}
    bubble = bubbles["ev-w"]
    bubble.thumb_down.click()
    qtbot.waitUntil(lambda: client.rated == [("ev", "ev-w", "down")], timeout=3000)
    assert bubble.thumb_down.isChecked() and not bubble.thumb_up.isChecked()
    window._on_event({"type": "message_update", "room_id": "ev", "message_id": "ev-w",
                      "fields": {"eval_verdict": "pass"}})
    assert bubble.verdict_label.text() == "Evaluator: pass"
    _settle(window)


def test_delegation_done_shows_a_tray_message(qtbot):
    window = _window(qtbot)
    shown = []

    class Tray:
        def showMessage(self, title, text, *args):  # noqa: N802 - Qt API
            shown.append((title, text))

        def __getattr__(self, _name):  # the status timer also paints the tray
            return lambda *a, **k: None

    window._tray = Tray()
    window._on_event({"type": "delegation_done", "room_id": "dg", "outcome": "pass", "rounds": 2,
                      "text": "Delegation in \u201cDeleg\u201d passed after 2 rounds."})
    assert shown and "passed after 2 rounds" in shown[0][1]
    assert "passed" in window.status_label.text()
    _settle(window)


def test_lab_datasets_feed_the_fine_tune_picker_and_the_totals(qtbot):
    window = _window(qtbot, Client())
    _lists(window)
    page = window.lab_page
    ex = {"id": "m1", "pair_key": "k", "messages": [{"role": "user", "content": "q"},
                                                     {"role": "assistant", "content": "a"}]}
    datasets.record_exchange(ex, "chosen")
    datasets.record_exchange(dict(ex, id="m2"), "rejected")
    page.refresh_datasets()
    labels = [page.train_pick.itemText(i) for i in range(page.train_pick.count())]
    assert any(datasets.REJECTED_FILE in label for label in labels)
    sft_or_hold = datasets.HOLDOUT_FILE if datasets.in_holdout("m1") else datasets.SFT_FILE
    if sft_or_hold == datasets.SFT_FILE:
        index = next(i for i, label in enumerate(labels) if datasets.SFT_FILE in label)
        page.train_pick.setCurrentIndex(index)
        page._train_picked(index)
        assert page.train_data.text().endswith(datasets.SFT_FILE)
    assert "rejected 1" in page.eval_chat_counts.text()
    _settle(window)
