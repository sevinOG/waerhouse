"""Plain chat after a media call: request-wording helpers, transcript clean-up, reply/source resolution.
Mocks only, no GPU."""

from __future__ import annotations

import pytest

from tests.test_reply_edit import _Img, _ctx, _png, tool_env  # noqa: F401
from waerhouse.agents import agent_from_dict
from waerhouse.rooms import is_failure_echo
from waerhouse.safety.intent import decline_reason
from waerhouse.tools import builtin


@pytest.mark.parametrize("text", [
    "thats pretty good. try just a single woman",
    "ive restarted the application, try now",
    "try an image",
    "make an image",
    "try a video",
    "do an image of her, full body hands above head",
])
def test_real_requests_are_not_declined(text):
    assert decline_reason("a single woman, full body, hands above head", text) == ""


@pytest.mark.parametrize("text", [
    "strange, oh well. how are you this morning?",
    "how are you this morning?",
    "that was fun, thanks",
])
def test_plain_chat_is_still_not_a_media_request(text):
    assert decline_reason("a woman in a studio", text)


def test_a_plain_chat_message_does_not_block_the_media_tool(tool_env):
    # The last-message "direct ask" gate is gone: the tool may run when the agent
    # decides to, or when another room member asked. Safety checks still run.
    prov = _Img()
    result = builtin.tool_make_media(_ctx(prov, {}, user_text="how are you this morning?"),
                                     {"prompt": "a woman in a studio", "kind": "image"})
    assert result.ran and not result.declined and prov.calls
    assert "did not ask for an image" not in (result.text or "")


@pytest.mark.parametrize("text,prompt", [
    ("make her blonde", "a woman with golden hair"),
    ("make her taller", "a tall woman in a red dress"),
    ("draw my OC Kira at the beach", "a woman with silver hair on a sandy shore at sunset"),
    ("create a picture of a sunset", "golden hour sky over the ocean"),
])
def test_a_rephrased_prompt_is_not_declined(text, prompt):
    assert decline_reason(prompt, text) == ""


@pytest.mark.parametrize("text", ["what the heck man", "lol", "thanks, that was great", "how are you this morning?"])
def test_reactions_and_plain_chat_still_get_no_request_wording(text):
    assert decline_reason("a woman with golden hair", text) == "no-request-wording"


def test_a_rephrased_prompt_runs_the_tool(tool_env):
    prov = _Img()
    result = builtin.tool_make_media(_ctx(prov, {}, user_text="make her blonde"),
                                     {"prompt": "a woman with golden hair", "kind": "image"})
    assert result.ran and not result.declined and prov.calls
    assert "did not match" not in (result.text or "") and "call make_media again" not in (result.text or "")


def test_an_unresolvable_source_makes_nothing_and_says_so(tool_env):
    prov = _Img()
    result = builtin.tool_make_media(_ctx(prov, {}, user_text="make it night"),
                                     {"prompt": "the house at night", "kind": "image", "source_media_id": "a06b621617e9"})
    assert not result.ran and result.declined and not prov.calls and "couldn't find" in result.text  # no silent new one


def test_a_message_or_agent_id_as_the_source_resolves_to_this_chats_media(tool_env):
    prov = _Img()
    media = {"m1": (_png("red"), "image/png")}
    ref = {"msg1": "m1", "a06b621617e9": "m1"}
    ctx = _ctx(prov, media, user_text="make it night", resolve_media=lambda r: ref.get(r, ""))
    for source in ("msg1", "a06b621617e9"):
        prov.calls.clear()
        result = builtin.tool_make_media(ctx, {"prompt": "the same scene at night", "kind": "image", "source_media_id": source})
        assert result.ran and prov.calls[0][1] == _png("red")


def test_failure_echo_detection_only_hits_short_failure_lines():
    assert is_failure_echo("That one didn't go through, so it didn't get made. 📸")
    assert not is_failure_echo("Good morning! I'm doing well, how about you?")
    assert not is_failure_echo("The first one didn't go through. " + "Anyway here is a long story about my morning. " * 8)


def test_the_transcript_drops_old_failure_lines_so_plain_chat_isnt_poisoned(tmp_path):
    from tests.test_rooms import _agent, _engine, _room

    ada = _agent("ada", "Ada")
    store, engine, _log = _engine(tmp_path, [])
    _room(store, [ada])
    history = [
        {"role": "user", "speaker_name": "You", "text": "try an image", "kind": "chat"},
        {"role": "agent", "speaker_id": "ada", "speaker_name": "Ada", "kind": "chat",
         "text": "That one didn't go through, so it didn't get made. 📸"},
        {"role": "user", "speaker_name": "You", "text": "how are you this morning?", "kind": "chat"},
    ]
    rows = engine._model_messages(agent_from_dict(ada), history, store.get_room("lab"))
    transcript = rows[-1]["content"]
    assert "didn't go through" not in transcript and "how are you this morning?" in transcript


def test_media_refs_resolve_inside_the_chat_only(tmp_path):
    from tests.test_rooms import _agent, _engine, _room

    ada = _agent("ada", "Ada")
    store, engine, _log = _engine(tmp_path, [])
    _room(store, [ada])
    store.upsert_room({"id": "other", "name": "Other", "member_ids": ["ada"]})
    mine = store.save_media(_png("red"), "image/png")
    theirs = store.save_media(_png("green"), "image/png")
    store.append_message({"id": "m1", "room_id": "lab", "role": "agent", "speaker_id": "ada", "text": "", "media_id": mine})
    store.append_message({"id": "t1", "room_id": "lab", "role": "agent", "speaker_id": "ada", "text": "hello"})
    store.append_message({"id": "m2", "room_id": "other", "role": "agent", "speaker_id": "ada", "text": "", "media_id": theirs})
    resolve = engine._resolve_media_ref
    assert resolve("lab", mine) == mine                 # the media id itself
    assert resolve("lab", "m1") == mine                 # the message that holds it
    assert resolve("lab", "ada") == mine                # an agent id (a reply to its text): the latest media it made here
    assert resolve("lab", "t1") == ""                   # a text-only message has nothing to edit
    assert resolve("lab", theirs) == ""                 # another chat's media is out of reach
    assert resolve("lab", "../../etc/passwd") == ""


def test_the_reply_target_is_stored_on_the_message_and_survives_reload_and_deletion(tmp_path, monkeypatch):
    from tests.test_downloads import _host

    host, _folder = _host(tmp_path, monkeypatch, free_gb=200)
    store = host.store
    store.upsert_room({"id": "r1", "name": "One", "member_ids": []})
    media = store.save_media(_png(), "image/png")
    store.append_message({"id": "x", "room_id": "r1", "role": "agent", "speaker_id": "a", "speaker_name": "Ada",
                          "text": "", "media_id": media})
    host.engine.run = lambda *a, **k: None
    sent = host.post_message("r1", "make it night", reply_media_id=media)["message"]
    assert sent["reply_media_id"] == media and sent["reply_media_kind"] == "image"
    assert sent["reply_media_message_id"] == "x" and sent["reply_media_by"] == "Ada"
    stored = next(m for m in store.list_messages("r1") if m["id"] == sent["id"])
    assert stored["reply_media_id"] == media  # survives a reload
    store.mark_media_deleted("r1", media)
    stored = next(m for m in store.list_messages("r1") if m["id"] == sent["id"])
    assert stored["reply_media_deleted"] is True and not stored["reply_media_id"]


def test_agent_transcript_includes_the_text_reply_quote(tmp_path):
    from tests.test_rooms import _agent, _engine, _room
    from waerhouse.agents import agent_from_dict

    ada = _agent("ada", "Ada")
    store, engine, _log = _engine(tmp_path, [])
    _room(store, [ada])
    history = [
        {"role": "agent", "speaker_id": "gork", "speaker_name": "Gork", "kind": "chat",
         "text": "try softer lighting"},
        {"role": "user", "speaker_name": "You", "kind": "chat", "text": "yeah do this one",
         "reply_to": "gork", "reply_to_name": "Gork", "reply_preview": "try softer lighting",
         "reply_message_id": "m9"},
    ]
    rows = engine._model_messages(agent_from_dict(ada), history, store.get_room("lab"))
    transcript = rows[-1]["content"]
    assert 'User (replying to Gork: "try softer lighting"): yeah do this one' in transcript

