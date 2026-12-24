"""Eval results on the Lab page, and model picking that does not start llama-server."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox, QPlainTextEdit, QPushButton

from waerhouse.lab.eval import apply_vote, list_evals, load_eval, local_model_names, save_eval
from waerhouse.localgen.models import models_dir
from waerhouse.paths import data_dir
from tests.test_lab_page import _settle, _window

_REPLY_A = "REPLY_A_UNIQUE_LINE"
_REPLY_B = "REPLY_B_UNIQUE_LINE"
_PROMPT = "SECRET_PROMPT_LINE"


def _gguf(name: str) -> None:
    folder = models_dir() / "gguf"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(b"gguf")


def _eval_record():
    save_eval({
        "id": "abc12345",
        "alias_a": "hero",
        "alias_b": "other",
        "rows": [{
            "prompt": _PROMPT,
            "reference": "",
            "reply_a": _REPLY_A,
            "reply_b": _REPLY_B,
            "vote": "",
        }],
    })


def test_results_card_votes_without_logging_replies(qtbot):
    _eval_record()
    window = _window(qtbot)
    page = window.lab_page
    page._reload_eval_results()
    assert page.eval_pick.count() == 1
    page.eval_pick.setCurrentIndex(0)
    page._show_eval()
    edits = page.eval_rows.findChildren(QPlainTextEdit)
    text = "\n".join(edit.toPlainText() for edit in edits)
    assert _REPLY_A in text and _REPLY_B in text
    assert all(edit.isReadOnly() for edit in edits)
    assert _REPLY_A not in page.hint.text()
    buttons = [button for button in page.eval_rows.findChildren(QPushButton) if button.text() == "A"]
    assert buttons
    buttons[0].click()
    _settle(window)
    assert "wins 1" in page.eval_scores.text()
    saved = load_eval("abc12345")
    assert saved["rows"][0]["vote"] == "a"
    listed = str(list_evals())
    assert _PROMPT not in listed and _REPLY_A not in listed
    log_root = data_dir() / "logs" / "lab"
    if log_root.is_dir():
        for path in log_root.glob("*.log"):
            assert _REPLY_A not in path.read_text(encoding="utf-8")
    skip = [button for button in page.eval_rows.findChildren(QPushButton) if button.text() == "Skip"]
    skip[0].click()
    _settle(window)
    assert load_eval("abc12345")["rows"][0]["vote"] == ""
    assert apply_vote("abc12345", 0, "tie")["rows"][0]["vote"] == "tie"


def test_model_combos_list_local_ggufs_and_stay_editable(qtbot):
    _gguf("hero.gguf")
    _gguf("other.gguf")
    assert "hero" in local_model_names()
    window = _window(qtbot)
    page = window.lab_page
    names = [page.eval_a.itemText(index) for index in range(page.eval_a.count())]
    assert "hero" in names and "other" in names
    assert page.eval_a.isEditable() and page.eval_b.isEditable()
    page.eval_a.setCurrentText("typed-by-hand")
    assert page.eval_a.currentText() == "typed-by-hand"
    assert page.findChild(type(page.eval_start), "evalBrowse") is not None


def test_start_eval_blocks_when_the_runtime_or_the_model_is_missing(qtbot, monkeypatch):
    started = []
    asked = []
    monkeypatch.setattr("waerhouse.lab.eval.start_eval", lambda *args, **kwargs: started.append(args))
    monkeypatch.setattr(
        "waerhouse.ui.lab_page.QMessageBox.question",
        lambda *args, **kwargs: asked.append(args) or QMessageBox.StandardButton.Yes,
    )
    monkeypatch.setattr("waerhouse.providers.llamacpp_server.find_server_exe", lambda *args, **kwargs: "")
    window = _window(qtbot)
    page = window.lab_page
    page.eval_a.setCurrentText("missing-a")
    page.eval_b.setCurrentText("missing-b")
    page.eval_file.setText(r"C:\prompts.txt")
    page.eval_start.click()
    _settle(window)
    assert started == [] and asked == []
    assert "not a GGUF" in page.hint.text()
    _gguf("hero.gguf")
    _gguf("other.gguf")
    page.eval_a.setCurrentText("hero")
    page.eval_b.setCurrentText("other")
    page.eval_start.click()
    _settle(window)
    assert started == [] and asked == []
    assert "Models tab" in page.hint.text()
    assert "llama-server" in page.hint.text()


def test_start_eval_asks_and_does_not_start_on_no(qtbot, monkeypatch):
    started = []
    monkeypatch.setattr("waerhouse.lab.eval.start_eval", lambda *args, **kwargs: started.append(args) or {"id": "abc", "kind": "eval"})
    monkeypatch.setattr("waerhouse.ui.lab_page._runtime_block_reason", lambda: "")
    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", lambda *args, **kwargs: QMessageBox.StandardButton.No)
    _gguf("hero.gguf")
    _gguf("other.gguf")
    window = _window(qtbot)
    page = window.lab_page
    page.eval_a.setCurrentText("hero")
    page.eval_b.setCurrentText("other")
    page.eval_file.setText(r"C:\prompts.txt")
    page.eval_start.click()
    _settle(window)
    assert started == []
    assert "not confirmed" in page.hint.text().lower()


def test_finished_eval_shows_up_when_results_refresh(qtbot):
    window = _window(qtbot)
    page = window.lab_page
    assert page.eval_pick.count() == 0
    _eval_record()
    page._reload_eval_results()
    assert page.eval_pick.count() == 1
    assert "abc12345" in page.eval_pick.itemText(0)


def test_the_runtime_check_runs_off_the_gui_thread_and_starts_from_the_callback(qtbot, monkeypatch):
    import threading

    seen = {}
    started = []

    def probe():
        seen["thread"] = threading.get_ident()
        return ""

    monkeypatch.setattr("waerhouse.ui.lab_page._runtime_block_reason", probe)
    monkeypatch.setattr("waerhouse.lab.eval.start_eval", lambda *args, **kwargs: started.append(args) or {"id": "abc", "kind": "eval"})
    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    _gguf("hero.gguf")
    _gguf("other.gguf")
    window = _window(qtbot)
    page = window.lab_page
    page.eval_a.setCurrentText("hero")
    page.eval_b.setCurrentText("other")
    page.eval_file.setText(r"C:\prompts.txt")
    page.eval_start.click()
    assert page.eval_start.isEnabled() is False  # held while the check runs
    assert started == []
    _settle(window)
    _settle(window)
    assert seen["thread"] != threading.get_ident()
    assert len(started) == 1
    assert page.eval_start.isEnabled() is True


def test_a_blocked_runtime_check_shows_the_reason_and_starts_nothing(qtbot, monkeypatch):
    asked = []
    started = []
    monkeypatch.setattr("waerhouse.ui.lab_page._runtime_block_reason", lambda: "The runtime is down.")
    monkeypatch.setattr("waerhouse.lab.eval.start_eval", lambda *args, **kwargs: started.append(args))
    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", lambda *args, **kwargs: asked.append(1))
    _gguf("hero.gguf")
    _gguf("other.gguf")
    window = _window(qtbot)
    page = window.lab_page
    page.eval_a.setCurrentText("hero")
    page.eval_b.setCurrentText("other")
    page.eval_start.click()
    _settle(window)
    assert "runtime is down" in page.hint.text().lower()
    assert asked == [] and started == []
    assert page.eval_start.isEnabled() is True
