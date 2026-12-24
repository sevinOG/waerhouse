"""First-run Hero card: friendly Bring-Your-Own-Model prompt (no default model download)."""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QPushButton

from waerhouse.runtime.catalog import HERO_DEFAULT, alias_for
from waerhouse.ui.bootstrap_card import BootstrapCard, should_show


def test_no_default_hero_manifest():
    assert HERO_DEFAULT is None
    assert alias_for("MyModel-Q4_K_M.gguf") == "MyModel-Q4_K_M"
    assert alias_for("MyModel-Q4_K_M-00001-of-00002.gguf") == "MyModel-Q4_K_M"


def test_should_show_only_when_hero_on_llamacpp_without_model():
    hero = {"id": "h", "model": "", "provider_id": "p"}
    runtime = [{"id": "p", "kind": "llamacpp"}]
    settings = {"hero_bootstrap_done": False, "main_agent_id": "h"}
    assert should_show(settings, [hero], runtime) is True
    assert should_show({**settings, "hero_bootstrap_done": True}, [hero], runtime) is False
    assert should_show(settings, [{**hero, "model": "already-set"}], runtime) is False
    assert should_show(settings, [hero], [{"id": "p", "kind": "xai"}]) is False


class _FakeClient:
    def __init__(self, *, model=""):
        self.settings = {"hero_bootstrap_done": False, "main_agent_id": "h", "runtime_extra_dirs": []}
        self.agents = [{"id": "h", "name": "Hero", "model": model, "provider_id": "p"}]
        self.providers = [{"id": "p", "kind": "llamacpp"}]

    def get_settings(self):
        return dict(self.settings)

    def update_settings(self, **kw):
        self.settings.update(kw)
        return dict(self.settings)

    def list_agents(self):
        return [dict(a) for a in self.agents]

    def update_agent(self, agent_id, row):
        for i, a in enumerate(self.agents):
            if a["id"] == agent_id:
                self.agents[i] = dict(row)
        return dict(row)


def test_bootstrap_card_has_no_auto_download_and_explains_byom(qtbot, monkeypatch):
    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", lambda _s: [])
    client = _FakeClient()
    card = BootstrapCard(client)
    qtbot.addWidget(card)
    qtbot.waitUntil(lambda: card.models.count() == 1, timeout=3000)

    labels = " ".join(lbl.text() for lbl in card.findChildren(QLabel))
    assert "Add a model" in labels
    assert "GGUF" in labels
    assert "API provider" in labels
    assert "Qwen" not in labels and "Gemma" not in labels
    assert card.findChild(QPushButton, "bootstrapDownload") is None
    assert not card.use_btn.isEnabled()

    card.skip_btn.click()
    qtbot.waitUntil(lambda: client.settings.get("hero_bootstrap_done") is True, timeout=3000)


def test_bootstrap_card_uses_existing_gguf(qtbot, monkeypatch):
    monkeypatch.setattr(
        "waerhouse.ui.runtime_page.list_entries",
        lambda _s: [{"alias": "local-llama-8b", "source": "local"}],
    )
    client = _FakeClient()
    card = BootstrapCard(client)
    qtbot.addWidget(card)
    qtbot.waitUntil(lambda: card.use_btn.isEnabled(), timeout=3000)

    card.use_btn.click()
    qtbot.waitUntil(lambda: client.settings.get("hero_bootstrap_done") is True, timeout=3000)
    assert client.agents[0]["model"] == "local-llama-8b"


def test_bootstrap_card_add_folder_updates_extra_dirs(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr("waerhouse.ui.runtime_page.list_entries", lambda _s: [])
    monkeypatch.setattr(
        "waerhouse.ui.bootstrap_card.QFileDialog.getExistingDirectory",
        lambda *_a, **_kw: str(tmp_path),
    )
    client = _FakeClient()
    card = BootstrapCard(client)
    qtbot.addWidget(card)
    qtbot.waitUntil(lambda: card.models.count() == 1, timeout=3000)

    card.add_folder_btn.click()
    qtbot.waitUntil(lambda: str(tmp_path) in client.settings.get("runtime_extra_dirs", []), timeout=3000)
