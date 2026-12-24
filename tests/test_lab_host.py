"""Host-only Lab routes. Payloads stay free of prompt text."""

from __future__ import annotations

import pytest

from tests.test_host import _host
from waerhouse.client import ClientError, HostClient
from waerhouse.lab.eval import save_eval


def test_lab_routes_are_host_only_and_hide_prompts(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        assert client.lab_jobs()["jobs"] == []
        spec = client.openapi()
        assert "/api/v1/lab/jobs" in spec["paths"]
        assert "/api/v1/lab/evals/{id}/vote" in spec["paths"]
        code = client.create_pairing_code()
        device = HostClient(host.base_url(), client.pair(code["code"])["token"])
        with pytest.raises(ClientError) as denied:
            device.lab_jobs()
        assert denied.value.status == 403
        with pytest.raises(ClientError) as bad:
            client.lab_start({"kind": "merge", "models": [], "prompt": "SECRET_PROMPT_LINE"})
        assert bad.value.status == 400
        assert "SECRET_PROMPT_LINE" not in str(bad.value)
        save_eval({
            "id": "abc123",
            "rows": [{
                "prompt": "SECRET_PROMPT_LINE",
                "reference": "",
                "reply_a": "a",
                "reply_b": "b",
                "vote": "",
            }],
        })
        voted = client.lab_vote("abc123", 0, "a")
        assert voted["scores"]["wins_a"] == 1
        assert "SECRET_PROMPT_LINE" not in str(voted)
        with pytest.raises(ClientError) as missing:
            client.lab_job("abcdef")
        assert missing.value.status == 404
    finally:
        host.stop()
