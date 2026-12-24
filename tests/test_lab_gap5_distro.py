"""The Lab distro box is the lab_wsl_distro setting, and a bad name is not written."""

from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

from tests.test_lab_page import _settle, _window
from waerhouse.store import Store


def test_the_box_loads_the_saved_distro(qtbot):
    Store().save_settings({"lab_wsl_distro": "Ubuntu"})
    window = _window(qtbot)
    assert window.lab_page.distro.text() == "Ubuntu"


def test_editing_finished_saves_a_plain_name(qtbot):
    window = _window(qtbot)
    page = window.lab_page
    page.distro.setText("  Debian  ")
    page.distro.editingFinished.emit()
    assert Store().settings()["lab_wsl_distro"] == "Debian"
    assert page.distro.text() == "Debian"
    assert page.distro_note.text() == ""


def test_a_rejected_name_does_not_replace_the_saved_one(qtbot):
    Store().save_settings({"lab_wsl_distro": "Ubuntu"})
    window = _window(qtbot)
    page = window.lab_page
    for bad in ("Ubuntu;rm", "Ubuntu/evil", "a/b", "x" * 65, "name|pipe"):
        page.distro.setText(bad)
        page.distro.editingFinished.emit()
        assert Store().settings()["lab_wsl_distro"] == "Ubuntu"
        assert page.distro.text() == "Ubuntu"
        assert "not saved" in page.distro_note.text().lower()


def test_install_uses_the_saved_distro_and_a_bad_name_starts_nothing(qtbot, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "waerhouse.lab.deps.install_wsl",
        lambda distro, *args, **kwargs: seen.append(distro) or (True, "ok"),
    )
    window = _window(qtbot)
    page = window.lab_page
    page.distro.setText("Ubuntu")
    page.install_wsl.click()
    _settle(window)
    assert seen == ["Ubuntu"]
    assert Store().settings()["lab_wsl_distro"] == "Ubuntu"

    page.distro.setText("Ubuntu;rm")
    page.install_wsl.click()
    _settle(window)
    assert seen == ["Ubuntu"]
    assert Store().settings()["lab_wsl_distro"] == "Ubuntu"
    assert "not saved" in page.distro_note.text().lower()


def test_fine_tune_preview_reads_the_saved_distro(qtbot, monkeypatch):
    called = []

    def preflight(distro, **kwargs):
        called.append(distro)
        return {"ok": False, "reason": "no gpu", "distro": distro, "rows": []}

    monkeypatch.setattr("waerhouse.lab.wsl.preflight", preflight)
    monkeypatch.setattr("waerhouse.lab.train.validate_dataset", lambda path: 1)
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda cfg: "")
    monkeypatch.setattr(
        "waerhouse.ui.lab_page.QMessageBox.question",
        lambda *args, **kwargs: QMessageBox.StandardButton.No,
    )
    window = _window(qtbot)
    page = window.lab_page
    page.train_data.setText("rows.jsonl")
    page.train_base.setText("base-folder")
    page.distro.setText("Debian")
    page.train_start.click()
    _settle(window)
    assert called == ["Debian"]
    assert Store().settings()["lab_wsl_distro"] == "Debian"
