"""Safety audit rows say which text tripped the media filter, which youth/size words the agent's prompt added, and the
prompt child checker's answer token. Fixed ids and tokens only; never prompt text. Text only, no images."""

from __future__ import annotations

import pytest

from waerhouse.safety import checker as ck
from waerhouse.safety import prompts

class _Said:
    label = "fake-checker"

    def __init__(self, reply):
        self.reply = reply

    def check_text(self, text):
        parsed = ck.parse_child_reply(self.reply)
        return "child-check-yes" if parsed else ("" if parsed is False else "child-check-error")


@pytest.fixture
def rows(monkeypatch):
    got = []
    monkeypatch.setattr(prompts, "record", lambda event, **kw: got.append(dict(kw, event=event)))
    monkeypatch.setattr(prompts, "footer_sha256", lambda: "f")
    return got


def test_a_media_filter_block_logs_which_text_and_what_the_agent_added(rows):
    with pytest.raises(prompts.SafetyRefusal):
        prompts.prepare_generation("a cute young woman at the playground", adult=True, user_text="a woman at the park",
                                   checker=_Said("NO"), user_age=30)
    row = [r for r in rows if r.get("category") == "media-filter"][-1]
    assert row["reason"].startswith("in=prompt;rule=")
    assert row["flags"].startswith("prompt:") and "user:-" in row["flags"]
    assert row["added"] == "young,cute" and row["reason"] == "in=prompt;rule=always"
    assert "playground" not in str(row)  # no prompt text in the row


@pytest.mark.parametrize("reply,category,said", [("YES", "child-check-yes", "YES"), ("Sure, I can't", "child-check-error", "OTHER"),
                                                 ("", "child-check-error", "EMPTY")])
def test_the_child_checker_answer_token_is_logged(rows, reply, category, said):
    with pytest.raises(prompts.SafetyRefusal):
        prompts.prepare_generation("a woman on a beach", adult=True, user_text="a woman on a beach",
                                   checker=_Said(reply), user_age=30)
    row = rows[-1]
    assert row["category"] == category and row["said"] == said and row["checker"] == "fake-checker"


def test_a_pass_logs_the_no(rows):
    prompts.prepare_generation("a woman on a beach", adult=True, user_text="a woman on a beach", checker=_Said("NO"), user_age=30)
    assert rows[-1]["category"] == "pass" and rows[-1]["said"] == "NO"
