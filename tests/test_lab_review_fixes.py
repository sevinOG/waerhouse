"""Resume needs a confirm, eval ids follow the job-id rule, and eval text is shown as plain text."""

from __future__ import annotations

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QMessageBox

from tests.test_host import _host
from tests.test_lab_page import _settle, _window
from waerhouse.client import ClientError, HostClient
from waerhouse.lab.eval import LabError, apply_vote, eval_path, list_evals, load_eval, save_eval
from waerhouse.lab.jobs import new_job, save_job
from waerhouse.paths import data_dir


def test_host_resume_requires_boolean_confirmed(tmp_path, monkeypatch):
    host = _host(tmp_path)
    resumed = []
    monkeypatch.setattr(
        "waerhouse.lab.train.resume_train",
        lambda job_id, **kwargs: resumed.append(job_id) or {"id": job_id, "kind": "train", "status": "queued"},
    )
    job = save_job(new_job("train", status="failed", checkpoint="ckpt"))
    try:
        client = HostClient(host.base_url(), host.token)
        for body in (None, {}, {"confirmed": "true"}, {"confirmed": 1}, {"confirmed": False}):
            with pytest.raises(ClientError) as bad:
                client.lab_resume(job["id"], body)
            assert bad.value.status == 400
        assert resumed == []
        done = client.lab_resume(job["id"], {"confirmed": True})
        assert done["id"] == job["id"] and resumed == [job["id"]]
        assert "confirmed" in client.openapi()["paths"]["/api/v1/lab/jobs/{id}/resume"]["post"]["summary"]
    finally:
        host.stop()


def test_resume_button_waits_for_yes(qtbot, monkeypatch):
    resumed = []
    seen = {"answer": QMessageBox.StandardButton.No}

    def question(*args, **kwargs):
        seen["text"] = args[2]
        return seen["answer"]

    monkeypatch.setattr("waerhouse.ui.lab_page.QMessageBox.question", question)
    monkeypatch.setattr("waerhouse.lab.train.resume_train", lambda job_id, **kw: resumed.append(job_id) or {"id": job_id, "kind": "train"})
    job = save_job(new_job("train", status="failed", checkpoint="ckpt"))
    window = _window(qtbot)
    page = window.lab_page
    page.refresh_jobs()
    page.job_list.setCurrentRow(0)
    page.job_resume.setEnabled(True)
    page.job_resume.click()
    _settle(window)
    assert resumed == []
    assert "not confirmed" in page.hint.text().lower()
    assert "Free disk" in seen["text"] or "Not enough free disk" in seen["text"]
    seen["answer"] = QMessageBox.StandardButton.Yes
    page.job_resume.click()
    _settle(window)
    assert resumed == [job["id"]]


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/b", "abc", "abcde!", "x" * 12, "..\\..\\evil", "abc12345.json", "%2e%2e%2f"])
def test_eval_ids_follow_the_job_id_rule(bad):
    with pytest.raises(LabError):
        eval_path(bad)
    with pytest.raises(LabError):
        load_eval(bad)
    with pytest.raises(LabError):
        apply_vote(bad, 0, "a")
    with pytest.raises(LabError):
        save_eval({"id": bad, "rows": []})
    assert not list((data_dir() / "lab").glob("**/evil*"))


def test_a_good_id_and_a_hand_dropped_bad_file(tmp_path):
    save_eval({"id": "abcdef012345", "alias_a": "a", "alias_b": "b", "rows": []})
    folder = data_dir() / "lab" / "evals"
    (folder / "not-hex.json").write_text('{"id": "not-hex", "rows": []}', encoding="utf-8")
    assert [row["id"] for row in list_evals()] == ["abcdef012345"]
    assert load_eval("abcdef012345")["id"] == "abcdef012345"


def test_eval_text_is_plain_text(qtbot):
    save_eval({"id": "abc12399", "alias_a": "<b>a</b>", "alias_b": "b", "rows": [
        {"prompt": "<img src='file:///etc/passwd'><b>x</b>", "reference": "", "reply_a": "<i>r</i>", "reply_b": "s", "vote": "a"},
    ]})
    window = _window(qtbot)
    page = window.lab_page
    page._reload_eval_results()
    labels = [item for item in page.eval_rows.findChildren(QLabel)] + [page.eval_scores]
    assert labels
    for label in labels:
        assert label.textFormat() == Qt.TextFormat.PlainText
