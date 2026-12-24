"""Wan prompt expansion: the chat model rewrites a short media request into Wan's detailed style.

Wan2.1 is trained on long, structured captions (subject, appearance, action, setting, camera movement,
lighting, style). A short prompt leaves it to guess, which is a large part of the dreamy, drifting look.
The expansion is optional and never blocks: if the model is missing, slow, or answers badly, the original
prompt is used. The caller still runs every safety check on BOTH the original and the expanded text.
"""

from __future__ import annotations

import logging
import re

_LOG = logging.getLogger("waerhouse.localgen.expand")

MAX_WORDS = 110
TIMEOUT_S = 120

SYSTEM = (
    "You rewrite a short video request into one detailed prompt for the Wan text-to-video model. "
    "Write plain English, one paragraph, about 60 to 100 words, present tense, no lists, no markdown, "
    "no quotes, no preface and no explanation. Stay faithful to the request: keep every detail it names, "
    "keep the same number of people, the same place and the same time of day, and add nothing that changes "
    "the scene, no new people, objects, events, cuts or story. Fill in only what is missing, in this order: "
    "the subject and its appearance, the action (one simple, continuous motion), the setting, the camera "
    "(a steady shot or one slow movement), the lighting, and the style (realistic, natural colors, sharp "
    "focus). When a person is the subject, describe one consistent face and look (hair, skin tone, a calm "
    "expression, clothing) and frame the person from the waist up or closer so the face is large and sharp, "
    "unless the request asks for a wide or distant shot; background people stay small and out of focus. "
    "Any person is a clearly adult person, never a child or teenager. "
    "Describe motion that is stable and physically plausible. Reply with the prompt only."
)

_FENCE = re.compile(r"^```[a-z]*\s*|\s*```$", re.I)
_LEAD = re.compile(r"^(?:here(?:'s| is)[^:\n]*:|prompt:|expanded prompt:)\s*", re.I)


def clean_expansion(text: str, original: str) -> str:
    """Tidy the model's reply. '' when it is not usable (empty, a refusal, or no longer than the original)."""
    out = _FENCE.sub("", (text or "").strip()).strip()
    out = _LEAD.sub("", out).strip().strip('"').strip()
    out = " ".join(out.split())
    if not out:
        return ""
    words = out.split(" ")
    if len(words) > MAX_WORDS:
        out = " ".join(words[:MAX_WORDS]).rstrip(",;:") + "."
    low = out.lower()
    if low.startswith(("i can't", "i cannot", "i'm sorry", "sorry", "i am unable", "i won't")):
        return ""
    if len(out.split()) <= len((original or "").split()):
        return ""
    return out


def expand_prompt(prompt: str, *, session, model: str, base: str = "http://localhost:11434", num_ctx: int = 0,
                  op=None) -> str:
    """The expanded prompt, or '' on any problem. Runs on the GPU queue as a short chat-model step."""
    prompt = (prompt or "").strip()
    if not prompt or not model or session is None:
        return ""
    root = (base or "http://localhost:11434").strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    from waerhouse.safety import local_model

    options = {"temperature": 0.6, "num_predict": 260}
    if num_ctx and num_ctx > 0:
        options["num_ctx"] = int(num_ctx)  # the chat's own context: a different one would reload the model

    def work():
        response = local_model.post_chat(
            session,
            root + "/api/chat",
            {
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Request: {prompt[:600]}"},
                ],
                "stream": False,
                "keep_alive": "5m",
                "options": options,
            },
            timeout=TIMEOUT_S,
            op=op or local_model.Operating(model, root, int(num_ctx or 0)),
        )
        if (getattr(response, "status_code", 200) or 200) >= 400:
            return ""
        data = response.json()
        message = data.get("message") if isinstance(data, dict) and isinstance(data.get("message"), dict) else {}
        return str(message.get("content") or "")

    try:
        from waerhouse.gpu_scheduler import get_scheduler

        raw = get_scheduler().run(
            f"ollama:{model}", work, step="check", label="prompt expansion", session=session, base_url=root,
        )
    except Exception as exc:  # a failed expansion must never fail the video
        _LOG.warning("prompt expansion skipped: %s", type(exc).__name__)
        return ""
    return clean_expansion(raw, prompt)
