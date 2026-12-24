"""The host API: auth, loopback, pairing, and keys that never come back."""

from __future__ import annotations

import json
import threading
import time

import requests

from waerhouse.client import ClientError, HostClient
from waerhouse.host import Host
from waerhouse.host.schemas import REMOTE_WARNING
from waerhouse.providers.base import Turn
from waerhouse.safety.audit import audit_path
from waerhouse.safety.checker import AllowChecker


SECRET = "sk-SUPER-SECRET-VALUE"


class Hello:
    def chat(self, messages=None, **kwargs):
        return Turn(text="Hello from the lab.")

    def list_models(self):
        return ["grok-4"]

    def test_connection(self):
        return True, "connected"


class BoomSession:
    def get(self, url, headers=None, timeout=None, json=None):
        raise RuntimeError(f"failed with {SECRET}")

    def post(self, url, headers=None, timeout=None, json=None):
        raise RuntimeError(f"failed with {SECRET}")


def _write_profile(home, *, adult=True, name="Ada", dob=None):
    from datetime import date

    from waerhouse.profile import Profile, save_profile

    if dob is None:
        dob = date(1990, 1, 1) if adult else date(2015, 1, 1)
    save_profile(home, Profile(name, dob))


def _host(tmp_path, *, profile=True, adult=True, **kwargs):
    if profile:
        _write_profile(tmp_path, adult=adult)
    host = Host(tmp_path, checker=AllowChecker(), provider_factory=lambda profile, key, session: Hello(), **kwargs)
    host.start()
    return host


def test_auth_required_and_loopback_by_default(tmp_path):
    host = _host(tmp_path)
    try:
        assert host.httpd.server_address[0] == "127.0.0.1"
        bare = requests.get(host.base_url() + "/api/v1/agents", timeout=3)
        assert bare.status_code == 401
        client = HostClient(host.base_url(), host.token)
        settings = client.get_settings()
        assert settings["allow_remote"] is False
        assert settings["remote_warning"] == REMOTE_WARNING
        spec = client.openapi()
        assert "/api/v1/pair" in spec["paths"]
        assert "/api/v1/agents" in spec["paths"]
    finally:
        host.stop()


def test_pairing_expiry_onetime_and_revoke(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        minted = client.create_pairing_code()
        assert len(minted["code"]) == 6
        assert minted["expires_in"] == 300
        paired = client.pair(minted["code"])
        assert paired["token"]
        try:
            client.pair(minted["code"])
            raise AssertionError("code was reused")
        except ClientError as exc:
            assert exc.status == 400
            assert "invalid" in str(exc)

        code = host.mint_code()
        host.pair_codes[code]["expires"] = time.time() - 1
        try:
            client.pair(code)
            raise AssertionError("expired code worked")
        except ClientError as exc:
            assert exc.status == 400
            assert "expired" in str(exc)

        limited = Host(tmp_path / "limit", checker=AllowChecker(), provider_factory=lambda *args: Hello())
        limited.start()
        try:
            limiter = HostClient(limited.base_url(), limited.token)
            for _ in range(5):
                try:
                    limiter.pair("nope")
                    raise AssertionError("bad code was accepted")
                except ClientError as exc:
                    assert exc.status == 400
            try:
                limiter.pair("nope")
                raise AssertionError("rate limit missed")
            except ClientError as exc:
                assert exc.status == 429
        finally:
            limited.stop()

        fresh_home = tmp_path / "other"
        _write_profile(fresh_home)
        fresh = Host(fresh_home, checker=AllowChecker(), provider_factory=lambda *args: Hello())
        fresh.start()
        try:
            other = HostClient(fresh.base_url(), fresh.token)
            first = other.pair(other.create_pairing_code()["code"])
            device = other.list_devices()[0]
            raw = requests.get(
                fresh.base_url() + "/api/v1/devices",
                headers={"Authorization": "Bearer " + fresh.token},
                timeout=3,
            )
            assert first["token"] not in raw.text
            assert "token_hash" not in raw.text
            other.revoke_device(device["id"])
            assert other.list_devices() == []
            revoked = HostClient(fresh.base_url(), first["token"])
            try:
                revoked.list_rooms()
                raise AssertionError("revoked device still worked")
            except ClientError as exc:
                assert exc.status == 401
            logged = audit_path().read_text(encoding="utf-8")
            assert '"event":"pair"' in logged
            assert '"event":"revoke"' in logged
            assert first["token"] not in logged
        finally:
            fresh.stop()
    finally:
        host.stop()


def test_keys_never_returned(tmp_path):
    _write_profile(tmp_path)
    host = Host(tmp_path, checker=AllowChecker(), session=BoomSession())
    host.start()
    try:
        client = HostClient(host.base_url(), host.token)
        client.set_key("xai", SECRET)
        bodies = []
        for path in ("/api/v1/providers", "/api/v1/agents", "/api/v1/rooms", "/api/v1/settings", "/api/v1/openapi.json", "/api/v1/devices"):
            response = requests.get(
                host.base_url() + path,
                headers={"Authorization": "Bearer " + host.token},
                timeout=3,
            )
            assert response.status_code == 200
            bodies.append(response.text)
        provider = client.list_providers()
        assert provider[0]["key_status"] == "set"
        assert "key" not in provider[0] or provider[0].get("key") in {None, ""}
        tested = client.test_provider("xai")
        blob = "\n".join(bodies) + json.dumps(provider) + json.dumps(tested)
        assert SECRET not in blob
        assert tested["ok"] is False
        assert "redacted" in tested["detail"] or SECRET not in tested["detail"]
    finally:
        host.stop()


def test_client_round_trip_and_remote_bind(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Ada", kind="chat", reply_mode="always", provider_id="xai", model="grok-4")
        room = client.create_room("Lab", [agent["id"]])
        seen = []

        def listen():
            for event in client.events():
                seen.append(event)
                if event.get("type") == "run_done":
                    return

        thread = threading.Thread(target=listen, daemon=True)
        thread.start()
        time.sleep(0.4)
        posted = client.post_message(room["id"], "hi")
        assert posted["run_id"]
        thread.join(5)
        assert any(event.get("type") == "run_done" for event in seen)
        texts = [row["text"] for row in client.list_messages(room["id"])]
        assert "Hello from the lab." in texts
        client.update_settings(allow_remote=True)
        deadline = time.time() + 3
        while time.time() < deadline:
            if host.httpd is not None and host.httpd.server_address[0] == "0.0.0.0":
                break
            time.sleep(0.05)
        assert host.httpd.server_address[0] == "0.0.0.0"
    finally:
        host.stop()


def _auth(host):
    return {"Authorization": "Bearer " + host.token}


def test_onboarding_required_until_a_profile_exists(tmp_path):
    host = _host(tmp_path, profile=False)
    try:
        client = HostClient(host.base_url(), host.token)
        bare = requests.get(host.base_url() + "/api/v1/rooms", timeout=3)
        assert bare.status_code == 401
        for path in ("/api/v1/rooms", "/api/v1/agents", "/api/v1/rooms/missing/messages", "/api/v1/events"):
            response = requests.get(host.base_url() + path, headers=_auth(host), timeout=3)
            assert response.status_code == 409, path
            assert response.json()["error"] == "onboarding_required"
        spec = client.openapi()
        assert spec["openapi"]
        assert "/api/v1/profile" in spec["paths"]
        assert "adult" not in json.dumps(spec["components"]["schemas"]["Room"])
        assert set(spec["components"]["schemas"]["Profile"]["properties"]) == {"name", "is_adult", "onboarded"}
        paired = requests.post(host.base_url() + "/api/v1/pair", json={"code": "000000"}, timeout=3)
        assert paired.status_code != 409
        view = client.get_profile()
        assert view == {"name": "", "is_adult": False, "onboarded": False}
        assert "dob" not in view
    finally:
        host.stop()


def test_profile_validation_privacy_and_audit(tmp_path):
    host = _host(tmp_path, profile=False)
    try:
        client = HostClient(host.base_url(), host.token)
        for body, code in (
            ({"name": "", "dob": "1990-01-01"}, "invalid_name"),
            ({"name": "A" * 41, "dob": "1990-01-01"}, "invalid_name"),
            ({"name": "Ada", "dob": "not-a-date"}, "invalid_dob"),
            ({"name": "Ada", "dob": "2099-01-01"}, "invalid_dob"),
            ({"name": "Ada", "dob": "1800-01-01"}, "invalid_dob"),
        ):
            response = requests.put(
                host.base_url() + "/api/v1/profile",
                headers=_auth(host),
                json=body,
                timeout=3,
            )
            assert response.status_code == 400
            assert response.json()["error"] == code
            assert "2099" not in response.text
            assert "1800" not in response.text
        saved = client.update_profile("Ada", "1992-03-04")
        assert saved == {"name": "Ada", "is_adult": True, "onboarded": True}
        assert "1992" not in json.dumps(saved)
        fetched = requests.get(host.base_url() + "/api/v1/profile", headers=_auth(host), timeout=3)
        assert fetched.status_code == 200
        assert "dob" not in fetched.json()
        assert "1992-03-04" not in fetched.text
        renamed = client.update_profile("Ada Lovelace", "1992-03-04")
        assert renamed["name"] == "Ada Lovelace"
        logged = audit_path().read_text(encoding="utf-8") if audit_path().is_file() else ""
        assert "dob_changed" not in logged
        changed = client.update_profile("Ada Lovelace", "2010-05-02")
        assert changed["is_adult"] is False
        logged = audit_path().read_text(encoding="utf-8")
        assert "1992-03-04" not in logged
        assert "2010-05-02" not in logged
        rows = [json.loads(line) for line in logged.splitlines() if "dob_changed" in line]
        assert rows[-1]["event"] == "profile dob_changed"
        assert rows[-1]["adult_before"] is True
        assert rows[-1]["adult_after"] is False
        assert "dob" not in rows[-1]
        assert set(rows[-1]) <= {"ts", "event", "adult_before", "adult_after", "safety"}

        code = client.create_pairing_code()["code"]
        device = HostClient(host.base_url(), client.pair(code)["token"])
        remote = device.get_profile()
        assert remote["onboarded"] is True
        assert "dob" not in remote
        try:
            device.update_profile("Sam", "1991-01-01")
            raise AssertionError("a paired device changed the profile")
        except ClientError as exc:
            assert exc.status == 403
    finally:
        host.stop()


def test_dob_change_fails_closed_when_the_audit_cannot_be_written(tmp_path):
    host = _host(tmp_path)
    try:
        import shutil

        from waerhouse.profile import load_profile

        logs = host.store.home / "logs"
        shutil.rmtree(logs)
        logs.write_text("blocked", encoding="utf-8")
        before = (host.store.home / "profile.json").read_text(encoding="utf-8")
        response = requests.put(
            host.base_url() + "/api/v1/profile",
            headers=_auth(host),
            json={"name": "Ada", "dob": "2010-01-01"},
            timeout=3,
        )
        assert response.status_code == 500
        assert response.json()["error"] == "audit"
        assert "2010" not in response.text
        assert "1990" not in response.text
        assert (host.store.home / "profile.json").read_text(encoding="utf-8") == before
        assert load_profile(host.store.home).dob.isoformat() == "1990-01-01"
    finally:
        host.stop()


def test_minor_profile_blocks_media_on_the_api(tmp_path):
    host = _host(tmp_path, adult=False)
    try:
        client = HostClient(host.base_url(), host.token)
        try:
            client.create_agent(name="Cora", kind="media", provider_id="xai", model="grok-4")
            raise AssertionError("a minor profile created a media agent")
        except ClientError as exc:
            assert exc.status == 403
            assert "not_available" in str(exc)
        stored = {
            "id": "cora",
            "name": "Cora",
            "kind": "media",
            "provider_id": "xai",
            "model": "grok-4",
            "tool_media": True,
            "reply_mode": "mention",
            "enabled": True,
        }
        host.store.upsert_agent(stored)
        assert client.get_profile()["is_adult"] is False
        try:
            client.update_agent("cora", name="Cora 2")
            raise AssertionError("a minor profile edited a media agent")
        except ClientError as exc:
            assert exc.status == 403
            assert "not_available" in str(exc)
        assert host.store.get_agent("cora")["name"] == "Cora"
        room = client.create_room("Lab", ["cora"])
        assert "adult" not in room
        response = requests.post(
            host.base_url() + f"/api/v1/rooms/{room['id']}/messages",
            headers=_auth(host),
            json={"text": "draw a castle", "images": [{"mime": "image/png", "b64": "aaaa"}]},
            timeout=3,
        )
        assert response.status_code == 403
        assert response.json()["error"] == "not_available"
        assert "aaaa" not in response.text
        assert list((host.store.home / "media").glob("*")) == []
        media_id = host.store.save_media(b"png-bytes", "image/png")
        fetched = requests.get(host.base_url() + f"/api/v1/media/{media_id}", headers=_auth(host), timeout=3)
        assert fetched.status_code == 403
        assert fetched.json()["error"] == "not_available"
        assert fetched.content != b"png-bytes"
    finally:
        host.stop()


def test_adult_profile_generates_without_a_room_flag(tmp_path):
    host = _host(tmp_path)
    try:
        client = HostClient(host.base_url(), host.token)
        agent = client.create_agent(name="Cora", kind="media", provider_id="xai", model="grok-4", tool_media=True)
        assert agent["kind"] == "media"
        room = client.create_room("Lab", [agent["id"]])
        assert "adult" not in room
        assert "adult" not in client.list_rooms()[0]
        media_id = host.store.save_media(b"png-bytes", "image/png")
        data, mime = client.get_media(media_id)
        assert data == b"png-bytes"
        assert "png" in mime
    finally:
        host.stop()
