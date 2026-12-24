"""Lab starts only after a real confirmation, and the host refuses without it."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QMessageBox

from tests.test_host import _host
from tests.test_lab_page import _settle, _window
from waerhouse.client import ClientError, HostClient
from waerhouse.lab.eval import save_eval
from waerhouse.lab.jobs import new_job, save_job


def test_host_requires_boolean_confirmed(tmp_path, monkeypatch):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        bodies = [
            {"kind": "merge", "models": ["a", "b"], "prompt": "SECRET_PROMPT_LINE"},
            {"kind": "merge", "confirmed": "true"},
            {"kind": "merge", "confirmed": 1},
            {"kind": "merge", "confirmed": False},
            {"kind": "adapter", "confirmed": "yes"},
        ]
        for body in bodies:
            with pytest.raises(ClientError) as bad:
                client.lab_start(body)
            assert bad.value.status == 400
            assert "SECRET_PROMPT_LINE" not in str(bad.value)
        monkeypatch.setattr(
            "waerhouse.lab.merge.start_merge",
            lambda *args, **kwargs: {"id": "abc123", "kind": "merge", "status": "queued"},
        )
        job = client.lab_start({"kind": "merge", "models": ["a", "b"], "confirmed": True})
        assert job["id"] == "abc123"
        spec = client.openapi()
        assert "confirmed" in spec["paths"]["/api/v1/lab/jobs"]["post"]["summary"]
    finally:
        host.stop()


def test_merge_and_quantize_wait_for_yes(qtbot, monkeypatch):
    started = []
    seen = {}

    def question(*args, **kwargs):
        seen["text"] = args[2]
        return seen.get("answer", QMessageBox.StandardButton.No)

    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", question)
    monkeypatch.setattr("waerhouse.lab.deps.missing_packages", lambda finder=None: [])
    monkeypatch.setattr("waerhouse.lab.merge.start_merge", lambda *args, **kwargs: started.append("merge") or {"id": "m1", "kind": "merge"})
    monkeypatch.setattr("waerhouse.lab.quantize.start_quantize", lambda *args, **kwargs: started.append("quant") or {"id": "q1", "kind": "quantize"})
    window = _window(qtbot)
    page = window.lab_page
    page._apply_reasons()
    page.merge_a.setText(r"C:\models\alpha")
    page.merge_b.setText(r"C:\models\beta")
    page.merge_start.click()
    page.quant_source.setText(r"C:\models\hf")
    page.quant_name.setText("out.gguf")
    page.quant_start.click()
    _settle(window)
    assert started == []
    assert "not confirmed" in page.hint.text().lower()
    assert "estimate" in seen["text"].lower()
    assert "Free disk" in seen["text"] or "Not enough free disk" in seen["text"]
    seen["answer"] = QMessageBox.StandardButton.Yes
    page.merge_start.click()
    _settle(window)
    assert started == ["merge"]


def test_fine_tune_confirm_includes_disk_and_no_starts_nothing(qtbot, monkeypatch):
    started = []
    seen = {}

    def question(*args, **kwargs):
        seen["text"] = args[2]
        return QMessageBox.StandardButton.No

    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", question)
    monkeypatch.setattr("waerhouse.lab.train.validate_dataset", lambda path: 2)
    monkeypatch.setattr("waerhouse.lab.train.find_finetune", lambda settings=None, root=None: "")
    monkeypatch.setattr(
        "waerhouse.lab.wsl.preflight",
        lambda distro="", run=None: {"ok": True, "distro": "Ubuntu", "reason": ""},
    )
    monkeypatch.setattr("waerhouse.lab.train.start_train", lambda *args, **kwargs: started.append("train"))
    window = _window(qtbot)
    page = window.lab_page
    page.train_base.setText(r"C:\hf\base")
    page.train_data.setText(r"C:\set.jsonl")
    page._apply_reasons()
    page.train_start.click()
    _settle(window)
    assert started == []
    assert "not confirmed" in page.hint.text().lower()
    assert "Free disk" in seen["text"] or "Not enough free disk" in seen["text"]
    assert "DirectML is not offered" in seen["text"]


def test_job_timer_runs_only_while_the_lab_tab_is_showing_a_job(qtbot):
    window = _window(qtbot)
    page = window.lab_page
    window.main_tabs.setCurrentWidget(page)
    window.show()
    _settle(window)
    page.setVisible(True)
    assert page._job_timer.isActive() is False
    save_job(new_job("eval", status="running", progress=0.4))
    page._sync_job_timer()
    assert page.isVisible()
    assert page._job_timer.isActive() is True
    page.hide()
    assert page._job_timer.isActive() is False
    page.show()
    page._sync_job_timer()
    assert page._job_timer.isActive() is True
    save_eval({
        "id": "abcd1234",
        "alias_a": "a",
        "alias_b": "b",
        "rows": [],
    })
    save_job(new_job("eval", status="done", progress=1))
    # The running row is still there until we overwrite that same file. Mark every job done.
    from waerhouse.lab.jobs import list_jobs, save_job as write_job

    for job in list_jobs():
        job["status"] = "done"
        write_job(job)
    page._on_job_timer()
    assert page._job_timer.isActive() is False
    assert page.eval_pick.count() >= 1
    assert any("abcd1234" in page.eval_pick.itemText(i) for i in range(page.eval_pick.count()))
