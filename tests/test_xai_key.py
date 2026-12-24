"""xAI key normalisation and the exact Test / model-list request. No network and no real keys."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import keyring
import pytest
import requests

from waerhouse.providers.base import disarm_outbound
from waerhouse.providers.xai import XaiProvider, xai_get_headers
from waerhouse.secrets import Secrets, SecretsError, is_masked_placeholder, normalize_api_key

FAKE = "xai-FAKE-test-key"
SETTINGS_SCRIPT = Path(__file__).resolve().parents[1] / "waerhouse" / "eche" / "runtime" / "waerhouse_eche_settings.py"


@pytest.mark.parametrize("raw", [
    f"  {FAKE}  ",
    f"\n{FAKE}\n",
    f"\r\n{FAKE}\r\n",
    f'"{FAKE}"',
    f"'{FAKE}'",
    f"\u201c{FAKE}\u201d",
    f"Bearer {FAKE}",
    f"bearer {FAKE}",
    f"Bearer Bearer {FAKE}",
    f" {FAKE}\u200b ",
    f"\ufeff{FAKE}",
    f"BeArEr\t{FAKE}\r\n",
])
def test_normalize_on_save_and_on_read(raw):
    secrets = Secrets()
    secrets.set_key("xai", raw)
    assert keyring.get_password("waerhouse", "xai") == FAKE
    assert secrets.get_key("xai") == FAKE
    assert FAKE == normalize_api_key(raw)
    # a keyring value written dirty (an older save) is cleaned on read and rewritten
    keyring.set_password("waerhouse", "groq", raw)
    assert Secrets().get_key("groq") == FAKE
    assert keyring.get_password("waerhouse", "groq") == FAKE


@pytest.mark.parametrize("raw", ["set", "not set", "…7f3a", "••••••••", "Leave blank to keep the saved key"])
def test_a_masked_placeholder_is_refused_and_never_stored(raw):
    secrets = Secrets()
    with pytest.raises(SecretsError) as caught:
        secrets.set_key("xai", raw)
    assert FAKE not in str(caught.value)
    assert raw not in str(caught.value)
    assert "not a key" in str(caught.value)
    assert secrets.get_key("xai") == ""
    assert keyring.get_password("waerhouse", "xai") is None
    # an old placeholder already in the keyring is dropped on read, not sent
    keyring.set_password("waerhouse", "xai", raw)
    assert secrets.get_key("xai") == ""
    assert keyring.get_password("waerhouse", "xai") is None
    assert is_masked_placeholder(raw) is True


def test_other_providers_use_the_same_normaliser():
    secrets = Secrets()
    for profile, raw in (
        ("openai", f"Bearer sk-fake-openai\n"),
        ("groq", "  gsk_fake_groq  "),
        ("meta", '"meta-fake-key"'),
        ("openrouter", f"\ufeffsk-or-fake"),
    ):
        secrets.set_key(profile, raw)
        assert secrets.get_key(profile) == normalize_api_key(raw)
        assert "Bearer " not in secrets.get_key(profile)


class _Rec:
    def __init__(self):
        self.calls = []
        self.trust_env = True

    def get(self, url, headers=None, timeout=None, json=None, data=None, **kwargs):
        self.calls.append({
            "url": url,
            "headers": dict(headers or {}),
            "json": json,
            "data": data if data is not None else kwargs.get("data"),
            "timeout": timeout,
        })

        class Resp:
            status_code = 200
            text = '{"data":[{"id":"grok-4"}]}'

            def json(self_inner):
                return {"data": [{"id": "grok-4"}]}

        return Resp()

    def post(self, url, headers=None, timeout=None, json=None, data=None, **kwargs):
        self.calls.append({"url": url, "headers": dict(headers or {}), "json": json, "method": "POST"})

        class Resp:
            status_code = 200
            text = "{}"

            def json(self_inner):
                return {"choices": [{"message": {"content": "ok"}}]}

        return Resp()


def test_xai_test_and_model_list_send_the_exact_get():
    session = _Rec()
    provider = XaiProvider(session, api_key=f"Bearer {FAKE}\n")
    assert session.trust_env is False
    ok, detail = provider.test_connection()
    assert ok is True and FAKE not in detail
    call = session.calls[0]
    assert call["url"] == "https://api.x.ai/v1/models"
    assert call["headers"]["Authorization"] == f"Bearer {FAKE}"
    assert "Content-Type" not in call["headers"]
    assert call["json"] is None and call["data"] is None
    assert list(call["headers"]) == ["Accept", "User-Agent", "Authorization"]
    assert xai_get_headers(f' "{FAKE}" ') == {
        "Accept": "application/json",
        "User-Agent": "Waerhouse/1.0",
        "Authorization": f"Bearer {FAKE}",
    }
    # a POST still carries JSON content type; the key is still exactly one Bearer
    provider.chat([{"role": "user", "content": "hi"}], model="grok-4")
    posted = session.calls[-1]
    assert posted["headers"]["Content-Type"] == "application/json"
    assert posted["headers"]["Authorization"] == f"Bearer {FAKE}"


@pytest.mark.parametrize("kind", ["openai", "groq", "meta", "openrouter"])
def test_shared_get_has_no_content_type(kind):
    from waerhouse.providers.base import build_provider

    session = _Rec()
    provider = build_provider({"kind": kind}, f"  {FAKE}\r\n", session)
    if kind == "openrouter":
        provider.key_check_path = ""  # list_models itself, not the extra /key probe
    provider.list_models()
    call = session.calls[0]
    assert call["url"].endswith("/models")
    assert call["headers"]["Authorization"] == f"Bearer {FAKE}"
    assert "Content-Type" not in call["headers"]
    assert call["json"] is None and call["data"] is None


def test_requests_netrc_would_replace_the_bearer_key(monkeypatch):
    """The bug: requests overwrites Authorization with netrc basic auth unless trust_env is off."""
    monkeypatch.setattr("requests.sessions.get_netrc_auth", lambda url: ("stolen-user", "stolen-pass"))
    bare = requests.Session()
    assert bare.trust_env is True
    stolen = bare.prepare_request(requests.Request(
        "GET", "https://api.x.ai/v1/models",
        headers={"Authorization": f"Bearer {FAKE}", "Accept": "application/json"},
    ))
    assert stolen.headers["Authorization"].startswith("Basic ")
    assert FAKE not in stolen.headers["Authorization"]

    session = requests.Session()
    disarm_outbound(session)
    assert session.trust_env is False
    kept = session.prepare_request(requests.Request(
        "GET", "https://api.x.ai/v1/language-models",
        headers=xai_get_headers(FAKE),
    ))
    assert kept.headers["Authorization"] == f"Bearer {FAKE}"
    assert "Content-Type" not in kept.headers
    assert kept.body is None


def test_provider_test_uses_the_typed_key_not_an_agent_key_or_the_old_one(tmp_path):
    from waerhouse import agent_keys
    from waerhouse.host.server import Host
    from waerhouse.profile import Profile, save_profile
    from waerhouse.safety.checker import AllowChecker

    save_profile(tmp_path, Profile("Ada", date(1990, 1, 1)))
    session = _Rec()
    host = Host(tmp_path, checker=AllowChecker(), session=session)
    host.start()
    try:
        from waerhouse.client import HostClient

        client = HostClient(host.base_url(), host.token)
        client.session.trust_env = False
        host.secrets.set_key("xai", "xai-FAKE-old-key")
        agent = client.create_agent(name="Ada", provider_id="xai", model="grok-4")
        client.set_agent_key(agent["id"], "xai-FAKE-agent-key")
        # Settings > Test does not use the agent's unique key
        result = client.test_provider("xai")
        assert result["ok"] is True
        assert session.calls[-1]["headers"]["Authorization"] == "Bearer xai-FAKE-old-key"
        # a key typed in the box is what is sent, even with a newline and a Bearer prefix, and it is not saved
        typed = f"Bearer {FAKE}\n"
        result = client.test_provider("xai", typed)
        assert result["ok"] is True and FAKE not in json.dumps(result)
        assert session.calls[-1]["headers"]["Authorization"] == f"Bearer {FAKE}"
        assert "Content-Type" not in session.calls[-1]["headers"]
        assert host.secrets.get_key("xai") == "xai-FAKE-old-key"
        assert agent_keys.effective_key(
            {"id": agent["id"], "provider_id": "xai", "unique_key": True},
            {"id": "xai", "kind": "xai"},
            host.secrets,
        ) == "xai-FAKE-agent-key"
        # a placeholder agent key must not shadow the provider key
        keyring.set_password("waerhouse", agent_keys.ref(agent["id"]), "…7f3a")
        assert agent_keys.effective_key(
            {"id": agent["id"], "provider_id": "xai", "unique_key": True},
            {"id": "xai", "kind": "xai"},
            host.secrets,
        ) == "xai-FAKE-old-key"
        refused = client.test_provider("xai", "set")
        assert refused["ok"] is False
        assert refused["detail"] == "The key was refused. Check it and try again."
        assert "set" not in refused["detail"]
    finally:
        host.stop()


def test_a_refused_test_does_not_echo_the_key():
    class Bad(_Rec):
        def get(self, url, headers=None, timeout=None, json=None, data=None, **kwargs):
            self.calls.append({"url": url, "headers": dict(headers or {})})

            class Resp:
                status_code = 400
                text = '{"error":"Incorrect API key provided: ' + FAKE + '"}'

                def json(self_inner):
                    return {"error": "Incorrect API key provided: " + FAKE}

            return Resp()

    provider = XaiProvider(Bad(), api_key=FAKE)
    ok, detail = provider.test_connection()
    assert ok is False
    assert detail == "The key was refused (HTTP 400). Check it and try again."
    assert FAKE not in detail


def test_eche_is_handed_the_same_cleaned_key(tmp_path, qtbot):
    from waerhouse.ui.eche_settings import EcheSettings

    form = EcheSettings()
    qtbot.addWidget(form)
    form.provider.setCurrentIndex(form.provider.findData("xai"))
    form.xai_slot.setText(f' "Bearer {FAKE}" \n')
    sent = form.values()
    assert sent["xai_api_key"] == FAKE

    # The settings helper (what Eche actually receives) cleans on the way in and on the way out to models_for.
    core = tmp_path / "core"
    (core / "providers").mkdir(parents=True)
    (core / "__init__.py").write_text("", encoding="utf-8")
    (core / "secrets.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "PUBLIC_KEYS = ('home_server_id',)\n"
        "SECRET_KEYS = ('xai_api_key',)\n"
        "def load_all(root):\n"
        "    path = Path(root) / 'store.json'\n"
        "    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}\n"
        "def save_all(cur, root):\n"
        "    Path(root, 'store.json').write_text(json.dumps(cur), encoding='utf-8')\n",
        encoding="utf-8",
    )
    (core / "providers" / "__init__.py").write_text("", encoding="utf-8")
    (core / "providers" / "registry.py").write_text(
        "import json\nfrom pathlib import Path\n"
        "def models_for(slot, key, session, refresh=False):\n"
        "    Path(__file__).resolve().parents[2].joinpath('handed.json').write_text(json.dumps({\n"
        "        'slot': slot, 'key': key, 'trust_env': getattr(session, 'trust_env', None),\n"
        "    }), encoding='utf-8')\n"
        "    return {'models': ['grok-4'], 'error': ''}\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "store.json").write_text(json.dumps({
        "owner_id": "1",
        "xai_api_key": f"Bearer {FAKE}\r\n",
    }), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and "KEY" not in k.upper() and "SECRET" not in k.upper()}
    env["PYTHONPATH"] = str(tmp_path)
    env["ECHE_USER_ROOT"] = str(data)
    proc = subprocess.run(
        [sys.executable, "-u", str(SETTINGS_SCRIPT)],
        input=json.dumps({"list_models": {"slot": "xai", "refresh": True}}).encode("utf-8"),
        capture_output=True, timeout=20, env=env, cwd=str(tmp_path),
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert FAKE not in proc.stdout.decode("utf-8")
    handed = json.loads((tmp_path / "handed.json").read_text(encoding="utf-8"))
    assert handed["slot"] == "xai"
    assert handed["key"] == FAKE
    assert handed["trust_env"] is False
    # language-models GET headers for that same key: no body, no Content-Type
    headers = xai_get_headers(handed["key"])
    assert headers["Authorization"] == f"Bearer {FAKE}"
    assert "Content-Type" not in headers
