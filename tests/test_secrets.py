"""Keys stay in the keyring. They are not written to JSON, repr, or the audit log."""

from __future__ import annotations

import json

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import NoKeyringError

from waerhouse.safety.audit import audit_path, record
from waerhouse.secrets import Secrets, SecretsError
from waerhouse.store import Store

SECRET = "sk-test-super-secret-value"


class FailKeyring(KeyringBackend):
    priority = 50

    def get_password(self, service, username):
        return None

    def set_password(self, service, username, password):
        raise NoKeyringError("no backend")

    def delete_password(self, service, username):
        raise NoKeyringError("no backend")


def test_key_is_not_in_json_repr_or_logs(tmp_path):
    store = Store(tmp_path)
    secrets = Secrets()
    secrets.set_key("xai", SECRET)
    assert secrets.status_label("xai") == "set"
    assert secrets.get_key("xai") == SECRET
    assert SECRET not in repr(secrets)
    assert SECRET not in str(secrets)
    store.upsert_provider({
        "id": "xai",
        "name": "xAI",
        "kind": "xai",
        "base_url": "https://api.x.ai/v1",
        "default_model": "grok-4",
    })
    blob = (tmp_path / "providers.json").read_text(encoding="utf-8")
    assert SECRET not in blob
    record("note", detail=f"prefix {SECRET} suffix")
    logged = audit_path().read_text(encoding="utf-8")
    assert SECRET not in logged
    assert "[redacted]" in logged
    row = json.loads(logged.strip().splitlines()[-1])
    assert "token" not in row


def test_missing_backend_refuses_to_save(monkeypatch):
    keyring.set_keyring(FailKeyring())
    secrets = Secrets()
    with pytest.raises(SecretsError) as caught:
        secrets.set_key("xai", SECRET)
    assert "not saved" in str(caught.value)
    assert SECRET not in str(caught.value)
    assert secrets.has_key("xai") is False
