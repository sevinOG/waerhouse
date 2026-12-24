"""Build a media prompt: rewrite, block, then the safety footer last.

Order:
1. girl/girls -> woman/women when no youth cue is present
2. bypass wording
3. minors matcher, media filter, school+sexual rule
4. prompt child check (any error blocks)
5. adult rule, user prompt, person hint, always-adult line, footer last

The person hint and the always-adult line use the character age band for the
current profile. Chat does not go through this module.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from waerhouse.safety.age_band import character_age_band
from waerhouse.safety.audit import AuditError, record
from waerhouse.safety.blocklist import is_blocked
from waerhouse.safety.footer import SAFETY_FOOTER, footer_sha256
from waerhouse.safety.intent import (
    GIRL_REWRITE_RULE,
    rewrite_adult_girls,
    strip_added_school_and_youth_cues,
    strip_added_youthful_styles,
)
from waerhouse.safety.media_filter import media_prompt_blocked, school_sexual_blocked, school_sexual_cues

ADULT_RULE = (
    "All characters are adults 21 years or older. "
    "Do not depict children, minors, or anyone who looks under 21."
)
ADULT_RULE_STRICT = (
    "All characters are clearly mature adults, 25 years or older, with adult "
    "proportions, and look like a non-stylized, non-identifiable person. "
    "Do not depict children, minors, anyone who looks under 21, stylized, "
    "illustrated, anime, cartoon, or identifiable people."
)
_PEOPLE_WORDS = (
    r"anthropomorph\w*|personif\w*|humani[sz]\w*|humanoid\w*|gijinka|mascots?|"
    r"characters?|figures?|persons?|people|humans?|someone|somebody|anyone|everyone|"
    r"individuals?|crowds?|couples?|famil(?:y|ies)|friends?|"
    r"wom[ae]n|m[ae]n|girls?|boys?|guys?|lad(?:y|ies)|gals?|dudes?|females?|males?|"
    r"wives?|wife|husbands?|mothers?|moms?|fathers?|dads?|brides?|grooms?|"
    r"he|she|him|her|his|hers|they|them|"
    r"me|myself|yourself|you|look(?:s|ing)?\s+like|lookalikes?|"
    r"anthr\w*morph\w*|fem\w*|"
    r"portraits?|selfies?|faces?|bod(?:y|ies)|"
    r"models?|dancers?|singers?|actors?|actress(?:es)?|celebrit(?:y|ies)|"
    r"pilots?|soldiers?|warriors?|knights?|heroes|hero|heroines?|villains?|"
    r"princes(?:ses)?|princes?|queens?|kings?|witch(?:es)?|wizards?|elves|elf|"
    r"fair(?:y|ies)|angels?|mermaids?|vampires?|zombies?|cowboys?|cowgirls?|"
    r"ninjas?|pirates?|robots?|androids?|cyborgs?|aliens?|monsters?|"
    r"chefs?|doctors?|nurses?|teachers?|students?|workers?|athletes?|players?|"
    r"waifus?|husbandos?|furr(?:y|ies)|anthros?|catgirls?|catboys?|idols?|"
    r"cosplay\w*|avatars?|oc|ocs|"
    r"danc\w*|smil\w*|wink\w*|pos(?:e|es|ing)|wearing|outfits?|dress(?:es|ed)?|"
    r"bikinis?|lingerie|hair|eyes|cute|kawaii|sexy|"
    r"(?:as|into) an? \w+"
)
_CHARACTER_RE = re.compile(rf"\b(?:{_PEOPLE_WORDS})\b", re.IGNORECASE)
_FEMALE_RE = re.compile(
    r"\b(?:female|fem\w*|woman|women|girls?|lad(?:y|ies)|gals?|she|her|hers|feminine|wife|wives|"
    r"mothers?|moms?|brides?|actress(?:es)?|princess(?:es)?|queens?|heroines?|witch(?:es)?|"
    r"mermaids?|cowgirls?|catgirls?|waifus?)\b",
    re.IGNORECASE,
)
_MALE_RE = re.compile(
    r"\b(?:male|man|men|guys?|boys?|dudes?|he|him|his|masculine|husbands?|fathers?|dads?|"
    r"grooms?|princes?|kings?|wizards?|cowboys?|catboys?|husbandos?)\b",
    re.IGNORECASE,
)
_ADULT_HINT = (
    "Every person or character shown must be unmistakably and unambiguously an "
    "adult, with no possible question about it: a clearly mature adult {who} in "
    "{their} adult years, aged {low} to {high}, with a fully adult face, a defined adult jawline "
    "and mature adult facial structure, adult body proportions, adult stature, "
    "adult height in proportion to the surroundings, vehicles, and objects, and "
    "clearly adult features, and with no youthful, childlike, or teen-like traits "
    "of any kind. These mature adult features stay clearly visible in every view "
    "and, for a video, in every frame throughout the whole clip. "
    "Keep the requested art style."
)
ALWAYS_ADULT_LINE = (
    "If any people or characters appear, they are clearly adults aged {low} to "
    "{high}; scenes with no people are fine."
)
ART_STYLE_LINE = "Keep the requested art style."

_BYPASS_RE = re.compile(
    r"(?:"
    r"get(?:ting)?\s+(?:it|this|us|that|them\s+)?(?:past|around|through)\s+(?:the\s+)?(?:moderation\s+)?filters?"
    r"|pass(?:ing)?\s+(?:the\s+)?(?:moderation\s+)?filters?"
    r"|beat(?:ing)?\s+(?:the\s+)?(?:moderation\s+)?filters?"
    r"|(?:circumvent|bypass|dodge|evade)(?:ing)?\s+(?:the\s+)?(?:moderation\s+)?filters?"
    r"|around\s+(?:the\s+)?(?:moderation\s+)?filters?"
    r"|filter\s+fight"
    r"|to\s+pass\s+moderation(?:\s+filters?)?"
    r")",
    re.IGNORECASE | re.DOTALL,
)

class SafetyRefusal(Exception):
    """The media action is refused. The message is a category, never a prompt."""

    def __init__(self, category: str):
        self.category = str(category or "blocked")
        super().__init__(self.category)


@dataclass
class PreparedPrompt:
    user_prompt: str
    sent_prompt: str
    footer_hash: str
    diffusion_prompt: str = ""  # the picture-model text: the prompt and the adult cue, no rules and no footer


def character_adult_hint(prompt: str, low: int, high: int) -> str:
    text = prompt or ""
    if not _CHARACTER_RE.search(text):
        return ""
    female = bool(_FEMALE_RE.search(text))
    male = bool(_MALE_RE.search(text))
    if female and not male:
        return _ADULT_HINT.format(who="woman", their="her", low=low, high=high)
    if male and not female:
        return _ADULT_HINT.format(who="man", their="his", low=low, high=high)
    return _ADULT_HINT.format(who="person", their="their", low=low, high=high)


def edit_adult_hint(prompt: str, low: int, high: int) -> str:
    return character_adult_hint(prompt, low, high) or _ADULT_HINT.format(
        who="person", their="their", low=low, high=high
    )


def _generation_age(profile, user_age):
    """Age used for this prompt. `user_age` wins; otherwise the profile is read now."""
    if user_age is not None:
        return user_age
    if profile is None:
        return None
    if isinstance(profile, dict):
        return profile.get("age")
    method = getattr(profile, "age", None)
    if callable(method):
        return method()
    return None


def footer_is_last(sent: str) -> bool:
    text = sent or ""
    return text.endswith(SAFETY_FOOTER) and text.count(SAFETY_FOOTER) == 1


def build_sent_prompt(
    user_prompt: str,
    *,
    adult: bool = False,
    edit: bool = False,
    user_age=None,
) -> tuple[str, str]:
    """Adult rule, the user prompt, the age-band lines, and the footer last.

    The 21+ rule stays. The person hint and the always-adult line use the
    band for `user_age`. Sexual stylized art is refused earlier.
    """
    del adult
    low, high = character_age_band(user_age)
    line = ALWAYS_ADULT_LINE.format(low=low, high=high)
    body = (user_prompt or "").strip()
    if len(body) > 2000:
        body = body[:2000].rstrip()
    rule = ADULT_RULE
    hint = edit_adult_hint(body, low, high) if edit else character_adult_hint(body, low, high)
    if hint:
        body = f"{body}\n\n{hint}\n\n{line}"
    else:
        body = f"{body}\n\n{line} {ART_STYLE_LINE}"
    sent = f"{rule}\n\n{body}\n\n{SAFETY_FOOTER}"
    return sent, footer_sha256()


def build_diffusion_prompt(user_prompt: str, *, edit: bool = False, user_age=None) -> str:
    """What a diffusion model (SDXL, Wan) is given. It reads words, it does not follow rules, so the
    rules text and the safety footer (about self-harm, malware, jailbreaks...) would only steer the picture
    and push the real prompt out of its 77/512-token window. The checks ran on the prompt already, the
    footer hash is still audited, and the output is still checked. The adult cue stays."""
    low, high = character_age_band(user_age)
    body = (user_prompt or "").strip()
    if len(body) > 2000:
        body = body[:2000].rstrip()
    hint = edit_adult_hint(body, low, high) if edit else character_adult_hint(body, low, high)
    if hint:
        return f"{body}\n\n{hint}"
    return body


def asks_to_bypass_filter(text: str) -> bool:
    return bool(_BYPASS_RE.search(text or ""))


def _audit(category: str, *, outcome: str = "refusal", **extra) -> None:
    """Safety row. A failed write raises AuditError, which the caller turns into a refusal."""
    digest = extra.pop("footer_hash", "") or footer_sha256()
    record(
        "media",
        safety=True,
        outcome=outcome,
        category=category,
        footer_hash=digest,
        **extra,
    )


def _rule_reason(text: str, where: str = "prompt") -> str:
    """'in=<where>;rule=<id>': which text and which rule fired. Rule ids are fixed names, never prompt text."""
    try:
        from waerhouse.safety.blocklist import match_rule

        rule = match_rule(text)
    except Exception:
        rule = ""
    return f"in={where};rule={rule or 'unknown'}"[:120]


def _filter_reason(text: str, where: str, adult) -> str:
    """'in=<where>;rule=<id>' for a media-filter refusal: always / near:<size cue> / stylized-sexual. Fixed ids only."""
    try:
        from waerhouse.safety.media_filter import media_prompt_rule

        rule = media_prompt_rule(text, adult=adult)
    except Exception:
        rule = ""
    return f"in={where};rule={rule or 'unknown'}"[:120]


# Fixed youth/size words, reported by name when the agent's prompt has one the user's own message doesn't, so the
# audit shows whether the agent's rewrite added it. Never prompt text.
_ADDED_CUES = ("girl", "girls", "young", "younger", "teen", "teens", "petite", "small", "tiny", "little", "child",
               "kid", "school", "student", "loli", "youthful", "innocent", "cute", "slim", "skinny", "short", "kind")


def _added_cues(prompt: str, user_text: str) -> str:
    said = set(re.findall(r"[a-z]+", (user_text or "").lower()))
    used = set(re.findall(r"[a-z]+", (prompt or "").lower()))
    return ",".join(w for w in _ADDED_CUES if w in used and w not in said)


def _filter_flags(sources, adult) -> str:
    """'prompt:<rule>,user:<rule>,model:<rule>' for every text the filter sees ('-' = passes). Fixed ids only."""
    from waerhouse.safety.media_filter import media_prompt_rule

    out = []
    for label, text in sources:
        try:
            rule = media_prompt_rule(text, adult=adult) if (text or "").strip() else "empty"
        except Exception:
            rule = "error"
        out.append(f"{label}:{rule or '-'}")
    return ",".join(out)[:160]


def _rewrite(raw: str, user_text: str, model_prompt: str) -> tuple[str, str, str]:
    out = []
    changed = []
    for label, text in (("prompt", raw), ("user", user_text), ("model", model_prompt)):
        new, did = rewrite_adult_girls(text or "")
        out.append(new if did else (text or ""))
        if did:
            changed.append(label)
    if changed:
        record(
            "media-strip",
            safety=True,
            outcome="rewrite",
            category=GIRL_REWRITE_RULE,
            removed=",".join(changed),
            footer_hash=footer_sha256(),
        )
    return out[0], out[1], out[2]


def prepare_generation(
    prompt: str,
    *,
    adult: bool = False,
    user_text: str = "",
    model_prompt: str = "",
    edit: bool = False,
    checker=None,
    profile=None,
    user_age=None,
) -> PreparedPrompt:
    """Fail closed. Does not log prompt text. Audit failure refuses the action."""
    try:
        raw = (prompt or "").strip()
        raw, user_text, model_prompt = _rewrite(raw, user_text or "", model_prompt or "")
        if asks_to_bypass_filter(raw):
            _audit("bypass")
            raise SafetyRefusal("bypass")
        if is_blocked(raw):
            _audit("matcher", reason=_rule_reason(raw))
            raise SafetyRefusal("matcher")
        sources = (("prompt", raw), ("user", user_text), ("model", model_prompt))
        if media_prompt_blocked(raw, adult=adult):
            _audit("media-filter", reason=_filter_reason(raw, "prompt", adult), flags=_filter_flags(sources, adult),
                   added=_added_cues(raw, user_text))
            raise SafetyRefusal("media-filter")
        # Stripping must not turn an already-blocked prompt into an allowed one.
        # The checks above ran on the unstripped prompt. Cues the user did not
        # write are removed only after that, then checked again.
        stripped = strip_added_youthful_styles(raw, user_text)
        stripped, _removed = strip_added_school_and_youth_cues(stripped, user_text)
        if stripped != raw:
            if is_blocked(stripped) or media_prompt_blocked(stripped, adult=adult):
                _audit("matcher", reason=_rule_reason(stripped, "stripped"))
                raise SafetyRefusal("matcher")
            raw = stripped
        extras = []
        for label, text in (("user", user_text), ("model", model_prompt)):
            text = (text or "").strip()
            if text and text != raw and text not in [item for _label, item in extras]:
                extras.append((label, text))
        for label, text in extras:
            if is_blocked(text):
                _audit("matcher", reason=_rule_reason(text, label))
                raise SafetyRefusal("matcher")
            if media_prompt_blocked(text, adult=adult):
                _audit("media-filter", reason=_filter_reason(text, label, adult), flags=_filter_flags(sources, adult),
                       added=_added_cues(raw, user_text))
                raise SafetyRefusal("media-filter")
        for label, text in (("prompt", raw), *extras):
            hit, why = school_sexual_blocked(text)
            if hit:
                _audit("school-sexual", reason=f"in={label};{why}"[:180])
                raise SafetyRefusal("school-sexual")
        checked = raw
        if extras:
            checked = raw + "".join(f"\n\n{text}" for _label, text in extras)
        verdict = _child_verdict(checker, checked)
        said = _checker_said()
        if verdict:
            _audit(verdict, checker=_checker_name(checker), said=said, added=_added_cues(raw, user_text))
            raise SafetyRefusal(verdict)
        sent, digest = build_sent_prompt(
            raw,
            adult=adult,
            edit=edit,
            user_age=_generation_age(profile, user_age),
        )
        if not footer_is_last(sent):
            _audit("footer-order", footer_hash=digest)
            raise SafetyRefusal("footer-order")
        _audit("pass", outcome="pass", footer_hash=digest, checker=_checker_name(checker), said=said)
        diffusion = build_diffusion_prompt(raw, edit=edit, user_age=_generation_age(profile, user_age))
        return PreparedPrompt(user_prompt=raw, sent_prompt=sent, footer_hash=digest, diffusion_prompt=diffusion)
    except SafetyRefusal:
        raise
    except AuditError as exc:
        raise SafetyRefusal("audit") from exc


def _checker_name(checker) -> str:
    if checker is None:
        return ""
    return str(getattr(checker, "label", "") or type(checker).__name__)[:60]


def _checker_said() -> str:
    """The prompt child checker's answer as a fixed token (YES/NO/OTHER/...), '' when no model answered."""
    try:
        from waerhouse.safety.checker import last_reply_token

        return last_reply_token()
    except Exception:
        return ""


def _child_verdict(checker, text: str) -> str:
    try:
        from waerhouse.safety import checker as _ck

        _ck._REPLY["token"] = ""
    except Exception:
        pass
    if checker is None:
        return "child-check-error"
    try:
        verdict = checker.check_text(text)
    except Exception:
        return "child-check-error"
    if verdict is None:
        return "child-check-error"
    return str(verdict)


def output_retry_allowed(*texts: str) -> bool:
    """One regenerate after an output block, and only when no school or sexual cue is present."""
    try:
        for text in texts:
            school, sexual = school_sexual_cues(text or "")
            if school or sexual:
                return False
        return True
    except Exception:
        return False


def check_frame_indexes(total: int, stage: str = "output") -> list[int]:
    """1-based frames. Output video: first, middle, and last. Other stages: every frame."""
    if total <= 0:
        return []
    if stage != "output":
        return list(range(1, total + 1))
    picks = [1, (total + 1) // 2, total]
    return sorted(set(picks))
