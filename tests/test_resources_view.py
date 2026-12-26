"""Resources tab adapter and formatting, plus the page with mock data. No real GPU or telemetry."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from waerhouse import resources_view as rv

GB = 1024 ** 3


def test_snapshot_parses_draft_shape():
    snap = rv.ResourceSnapshot.from_dict(rv.MOCK_RESOURCES)
    assert snap.gpu.name == "AMD Radeon RX 7900 XTX"
    assert snap.gpu.util_pct == 87
    assert round(snap.gpu.vram_total_bytes / GB) == 24
    assert snap.cpu.util_pct == 23
    assert snap.ram.total_bytes == 64 * GB


def test_snapshot_tolerates_missing_and_bad_fields():
    snap = rv.ResourceSnapshot.from_dict({"gpu": {"util_pct": "n/a", "vram_used_bytes": None}, "cpu": None})
    assert snap.gpu.util_pct is None and snap.gpu.vram_used_bytes is None
    assert snap.cpu.util_pct is None and snap.ram.total_bytes is None
    assert rv.ResourceSnapshot.from_dict(None).gpu.name == ""


def test_queue_orders_running_then_granted_then_queued_by_position():
    entries = rv.queue_from_dict(rv.MOCK_QUEUE)
    assert [e.job_id for e in entries] == ["j-101", "j-104", "j-102", "j-103", "j-105"]
    assert entries[2].position == 1 and entries[2].resource == "gpu"
    assert rv.queue_from_dict({"entries": "bad"}) == []


def test_unknown_state_falls_back_to_queued():
    assert rv.QueueEntry.from_dict({"state": "weird"}).state == "queued"


def test_formatting():
    assert rv.fmt_pct(None) == "--"
    assert rv.fmt_pct(86.6) == "87%"
    assert rv.fmt_pct(140) == "100%"
    assert rv.fmt_bytes(24 * GB) == "24.0 GB"
    assert rv.fmt_used_total(int(19.6 * GB), 24 * GB) == "19.6 GB / 24.0 GB"
    assert rv.fmt_used_total(None, None) == "--"
    assert rv.ratio_pct(12 * GB, 24 * GB) == 50
    assert rv.ratio_pct(1, 0) is None
    assert rv.fmt_secs(None) == "--"
    assert rv.fmt_secs(14) == "14s"
    assert rv.fmt_secs(125) == "2m 05s"
    assert rv.fmt_secs(3725) == "1h 02m"


def test_row_cells():
    entries = rv.queue_from_dict(rv.MOCK_QUEUE)
    assert rv.row_cells(entries[0]) == ["▶", "Waerhouse · Ada", "atomic-qwen4-35b", "GPU", "Running", "0s", "--"]
    assert rv.row_cells(entries[2])[0] == "1"
    assert rv.row_cells(entries[4])[5:] == ["2m 05s", "3m 00s"]


class _Broken:
    def resources(self):
        raise RuntimeError("boom")

    def queue(self):
        raise RuntimeError("boom")


def test_read_all_degrades_on_errors():
    snap, entries = rv.read_all(_Broken())
    assert snap.gpu.util_pct is None and entries == []
    snap, entries = rv.read_all(rv.MockSource())
    assert snap.cpu.util_pct == 23 and len(entries) == 5


def test_endpoint_source_uses_paths():
    calls = []

    def fetch(path):
        calls.append(path)
        return rv.MOCK_RESOURCES if path.endswith("resources") else rv.MOCK_QUEUE

    snap, entries = rv.read_all(rv.EndpointSource(fetch))
    assert calls == ["/v1/resources", "/v1/queue"]
    assert snap.gpu.util_pct == 87 and len(entries) == 5


def test_gpu_engine_util_sums_per_engine_type():
    header = ('"(PDH-CSV 4.0)","\\\\PC\\GPU Engine(pid_1_luid_0x0_0x1_phys_0_eng_0_engtype_3D)\\Utilization Percentage",'
              '"\\\\PC\\GPU Engine(pid_2_luid_0x0_0x1_phys_0_eng_0_engtype_3D)\\Utilization Percentage",'
              '"\\\\PC\\GPU Engine(pid_3_luid_0x0_0x1_phys_0_eng_1_engtype_Copy)\\Utilization Percentage"')
    row = '"12/24/2026 16:00:00.000","30.5","20.0","10.0"'
    assert rv.parse_gpu_engine_util(header + "\n" + row) == 50.5
    assert rv.parse_gpu_engine_util("") is None


def test_local_ram_and_cpu_readable_here():
    used, total = rv.read_ram()
    assert total is None or (used is not None and 0 <= used <= total)
    meter = rv._CpuMeter()
    assert meter.read() is None


def test_status_bar_no_longer_shows_vram():
    from waerhouse import status_probe

    line, tip = status_probe.summary({"gpu_used_gb": 19.6})
    assert "VRAM" not in line and "VRAM" not in tip


def test_page_renders_mock_data(qtbot):
    from waerhouse.ui.resources_page import ResourcesPage

    page = ResourcesPage(source=rv.MockSource())
    qtbot.addWidget(page)
    snap, entries = rv.read_all(rv.MockSource())
    page.apply_now(snap, entries)
    assert page.gpu_gauge.center == "87%"
    assert page.vram_gauge.detail == "19.6 GB / 24.0 GB"
    assert page.ram_gauge.detail == "21.4 GB / 64.0 GB"
    assert page.table.rowCount() == 5
    assert page.queue_summary.text() == "2 running · 3 queued"
    assert page.table.item(0, 0).text() != "Nothing running or queued."
    page.apply_now(rv.ResourceSnapshot(), [])
    assert page.gpu_gauge.center == "--"
    assert page.table.rowCount() == 1 and page.table.item(0, 0).text() == "Nothing running or queued."

def test_null_gpu_util_renders_dashes():
    assert rv.fmt_pct(None) == "--"


def test_local_source_prefers_broker_and_fills_nulls(monkeypatch):
    import sys
    import types

    broker_mod = types.ModuleType("waerhouse.scheduler_broker")

    class B:
        def resources_snapshot(self):
            return {"gpu": {"util_pct": None, "vram_used_bytes": 5 * GB, "vram_total_bytes": 24 * GB,
                            "name": "AMD Radeon RX 7900 XTX"},
                    "cpu": {"util_pct": 41.0}, "ram": {"used_bytes": None, "total_bytes": None}, "ts": 1.0}

        def queue_snapshot(self):
            return {"entries": [{"job_id": "job_b1", "client_id": "eche", "model": "atomic_qwen4",
                                 "resource": "gpu", "state": "queued", "position": 1, "wait_s": 9.0,
                                 "eta_s": 21.5, "enqueued_at": 0}], "ts": 1.0}

    broker_mod.get_broker = lambda: B()
    monkeypatch.setitem(sys.modules, "waerhouse.scheduler_broker", broker_mod)
    # Once the broker is merged, waerhouse.scheduler_broker is a package attribute;
    # `from waerhouse import scheduler_broker` returns that attribute, not sys.modules.
    import waerhouse
    monkeypatch.setattr(waerhouse, "scheduler_broker", broker_mod, raising=False)
    monkeypatch.setattr(rv, "_vram_used", lambda: 6 * GB)
    src = rv.LocalSource()
    monkeypatch.setattr(src._gpu, "read", lambda: 55.0)
    snap, entries = rv.read_all(src)
    assert snap.gpu.util_pct == 55.0  # broker left it null: filled from the desktop sampler
    assert snap.gpu.vram_used_bytes == 5 * GB and snap.gpu.name == "AMD Radeon RX 7900 XTX"
    assert snap.cpu.util_pct == 41.0
    assert snap.ram.total_bytes  # filled locally
    assert any(e.job_id == "job_b1" and e.client_id == "eche" and e.eta_s == 21.5 for e in entries)
