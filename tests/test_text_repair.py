"""Mojibake already in a room (UTF-8 read as latin-1/cp1252) is repaired when read and before a new reply is stored,
so the model no longer sees broken characters in its history and copies them (the live bug after the stream fix)."""

from __future__ import annotations

import json

from waerhouse.text_repair import fix_mojibake

LIVE = "Hey! Doing well, thanks\u00e2\u0080\u0094glad everyone else sounds good too. What\u00e2\u0080\u0099s up? I\u00e2\u0080\u0099m here"
FIXED = "Hey! Doing well, thanks\u2014glad everyone else sounds good too. What\u2019s up? I\u2019m here"


def test_latin1_and_cp1252_mojibake_are_undone():
    assert fix_mojibake(LIVE) == FIXED
    assert fix_mojibake("thanksâ€”glad Whatâ€™s â€œhiâ€\x9d") == "thanks—glad What’s “hi”"
    assert fix_mojibake("emoji \u00f0\u009f\u0098\u0084 ok") == "emoji 😄 ok"
    assert fix_mojibake("Ã©tÃ©") == "été"


def test_real_text_is_left_alone():
    for text in ["naïve façade, São Paulo — fine’s 😄 café", "plain ascii", "", "â alone", "Âge", "garçon à 5 €"]:
        assert fix_mojibake(text) == text
    assert fix_mojibake(None) is None


def test_mixed_reply_like_the_live_one():
    # one reply with a correct apostrophe and a copied broken dash: only the broken part changes
    text = "that\u2019s just data. It\u2019s quiet, which is fine\u00e2\u0080\u0094good enough"
    assert fix_mojibake(text) == "that\u2019s just data. It\u2019s quiet, which is fine\u2014good enough"


def test_store_repairs_on_read_without_rewriting_and_on_append(tmp_path):
    from waerhouse.store import Store

    store = Store(tmp_path)
    path = tmp_path / "messages" / "room1.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"id": "m1", "room_id": "room1", "role": "agent", "speaker_id": "a", "kind": "chat", "text": LIVE}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    before = path.read_bytes()
    assert store.list_messages("room1")[0]["text"] == FIXED
    assert store.get_message("room1", "m1")["text"] == FIXED
    assert path.read_bytes() == before  # read-time only: the file is not rewritten
    new = store.append_message({"id": "m2", "room_id": "room1", "role": "agent", "speaker_id": "a", "kind": "chat",
                                "text": "copied: I\u00e2\u0080\u0099m"})
    assert new["text"] == "copied: I\u2019m"
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[-1])["text"] == "copied: I\u2019m"


def test_the_model_history_is_repaired(tmp_path):
    from tests.test_llamacpp import _Session, _agent, _chunk, _engine, _room
    from waerhouse.rooms import Run

    session = _Session(lines=[_chunk(content="Fine\u2014thanks."), "data: [DONE]"])
    store, engine = _engine(tmp_path, session)
    ink = _agent("ink", "Inkling", provider_id="lc", model="atomic-inkling-2-mini")
    room = _room(store, [ink], max_hops=1)
    store.append_message({"id": "old", "room_id": "lab", "role": "agent", "speaker_id": "ink", "speaker_name": "Inkling",
                          "kind": "chat", "text": "x"})
    path = tmp_path / "messages" / "lab.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    old = json.loads(lines[-1])
    old["text"] = LIVE
    lines[-1] = json.dumps(old, ensure_ascii=False)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    engine.run(room, Run(id="r", room_id="lab"), "hi")
    sent = json.dumps([p["json"]["messages"] for p in session.posts], ensure_ascii=False)
    assert "\u00e2\u0080" not in sent and FIXED in sent
