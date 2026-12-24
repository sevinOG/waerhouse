"""Edit, inpaint or regenerate: what a request about earlier media means, decided from the user's own words.

The default for a reply to media, or for wording that changes something that is already there ("make it night",
"change her shirt to red", "fix the hands"), is an EDIT of that media: the source picture is always used and the
result stays close to it. A request that names one part of the picture ("her shirt", "the sky", "the hands") is an
INPAINT: only that region may change and everything else is copied back from the original. A brand new picture
(REGENERATE) is made only when the user explicitly asks for one ("make a new one", "start over", "from scratch").
The model's own `mode` argument can never turn an edit into a regeneration the user did not ask for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

EDIT, INPAINT, REGENERATE = "edit", "inpaint", "regenerate"
MODES = (EDIT, INPAINT, REGENERATE)

DEFAULT_EDIT_STRENGTH = 0.5          # how far an edit may depart from the source (1.0 = ignore it)
EDIT_STRENGTH_RANGE = (0.2, 0.9)
BIG_CHANGE_BUMP = 0.2                # "turn it into a painting": the whole picture may move further
BIG_CHANGE_CAP = 0.8
COMPOSE_STRENGTH = 0.8              # a new figure / a new pose or action: 0.5 left the picture nearly unchanged
COMPOSE_CAP = 0.85
INPAINT_BUMP = 0.4                   # inside the mask the change can be bold: the rest is restored from the source
INPAINT_RANGE = (0.6, 0.95)

# Only the user's explicit ask for a new picture counts.
_REGEN = re.compile(
    r"\b(?:"
    r"re-?generate|re-?gen|regen|"
    r"(?:make|do|draw|generate|create|give\s+me|try|want)\s+(?:me\s+)?(?:a\s+)?(?:brand[\s-]+)?(?:new|fresh|different|whole\s+new|completely\s+new|totally\s+new)\s+(?:one|image|picture|pic|version|video|clip|take)|"
    r"(?:a\s+)?(?:brand[\s-]+new|whole\s+new|completely\s+new|totally\s+new)\s+(?:one|image|picture|pic|version|video|clip)|"
    r"another\s+(?:one|image|picture|pic|version|take)|"
    r"from\s+scratch|start\s+(?:it\s+)?over|start\s+fresh|full\s+regen\w*|"
    r"redo\s+(?:it|the\s+whole\s+thing|everything)\s+(?:completely|entirely|from\s+scratch)|"
    r"scrap\s+(?:it|that|this)|ignore\s+the\s+(?:old|earlier|previous|original)\s+(?:one|image|picture|clip)"
    r")\b",
    re.IGNORECASE,
)

# Wording that changes the whole look, not a detail: the edit may move further from the source.
_BIG = re.compile(
    r"\b(?:completely|totally|entirely|drastically|radically|whole\s+(?:style|look|scene)|"
    r"(?:in|into|as)\s+(?:an?\s+)?(?:anime|cartoon|painting|oil\s+painting|watercolou?r|sketch|pixel\s+art|comic|3d\s+render|claymation)|"
    r"(?:turn|make)\s+(?:it|this|her|him|them)\s+(?:into|look\s+like)\s+(?:an?\s+)?(?:anime|cartoon|painting|sketch|comic)|"
    r"different\s+style|new\s+style|restyle|style\s+of|bigger\s+change|more\s+strongly|stronger\s+(?:edit|change))\b",
    re.IGNORECASE,
)

# Wording that changes what is IN the picture, not how it looks: a new person or figure, or a new pose or action.
# At the plain edit strength (0.5) Chroma keeps the composition, so "add a second woman" came back nearly unchanged
# (2026-11-21 08:31 and 08:35 ET). Such an edit gets more room (COMPOSE_STRENGTH), and it is never an inpaint: the
# new figure has no region in the source to mask.
_PEOPLE = (r"(?:wom[ae]n|m[ae]n|girls?|guys?|boys?|lady|ladies|persons?|people|figures?|characters?|friends?|"
           r"couple|partner|someone|somebody|dogs?|cats?|horses?|animals?)")
_COMPOSE = re.compile(
    rf"\b(?:add|adding|insert|include|put|place|bring\s+in|throw\s+in)\s+(?:in\s+)?"
    rf"(?:a|an|another|one\s+more|the|some|two|three|second|third|other|more)\s+(?:\w+\s+){{0,2}}{_PEOPLE}\b"
    r"|\b(?:second|third|another|other|new)\s+(?:wom[ae]n|m[ae]n|girl|guy|person|figure|character)\b"
    r"|\b(?:kiss\w*|hug\w*|embrac\w*|kneel\w*|crouch\w*|lying\s+down|lie\s+down|sitting|sit\s+down|standing\s+up|"
    r"wrapp?ed\s+around|arms?\s+(?:around|wrapped)|holding\s+hands|dancing|posing|new\s+pose|different\s+pose|"
    r"change\s+(?:her|his|their|the)\s+pose|facing\s+(?:away|the\s+camera|each\s+other)|turn(?:ed)?\s+around)\b",
    re.IGNORECASE,
)

# A region the user names: "change her shirt to red", "fix the hands", "make the sky purple", "replace the car with".
_VERBS = (r"change|fix|recolou?r|colou?r|replace|swap|remove|erase|edit|redo|repaint|"
          r"darken|brighten|lighten|update|adjust|alter|modify|enlarge|shrink|clean\s+up|touch\s+up")
# "make"/"turn" name a region only with a result after it ("make her hair blonde", not "make her taller").
_MAKE = r"make|turn|paint|colou?r"
_OWNERS = r"her|his|their|its|the|my|your|that|this|those|these"
_REGION = re.compile(
    rf"\b(?:{_VERBS})\s+(?:only\s+|just\s+)?(?:{_OWNERS})\s+"
    r"(?P<region>[a-z][a-z'\- ]{1,40}?)"
    r"(?=\s+(?:to|into|in|with|so|and|but|a|an|more|less|look|be|from|for|on|at|blue|red|green|black|white|"
    r"yellow|purple|pink|orange|brown|gold|silver|grey|gray|bigger|smaller|darker|lighter|brighter|longer|shorter)\b|"
    r"\s*[,.!?;]|\s*$)",
    re.IGNORECASE,
)
_AND = re.compile(
    rf"\band\s+(?:{_OWNERS})\s+(?P<region>[a-z][a-z'\-]{{1,20}}(?:\s[a-z][a-z'\-]{{1,20}})?)"
    r"(?=\s+(?:to|into|look|be|more|less|[a-z]+er|blue|red|green|black|white|yellow|purple|pink|orange|brown|blonde|blond|"
    r"gold|silver|grey|gray|dark|light|bright)\b)",
    re.IGNORECASE,
)
_REGION_MAKE = re.compile(
    rf"\b(?:{_MAKE})\s+(?:only\s+|just\s+)?(?:{_OWNERS})\s+"
    r"(?P<region>[a-z][a-z'\- ]{1,40}?)"
    r"(?=\s+(?:into|look|be|more|less|blue|red|green|black|white|yellow|purple|pink|orange|brown|gold|silver|grey|gray|"
    r"blonde|blond|dark|light|bright|bigger|smaller|darker|lighter|brighter|longer|shorter|[a-z]+er)\b)",
    re.IGNORECASE,
)
_ONLY = re.compile(r"\bonly\s+(?:change\s+|edit\s+)?(?:the\s+|her\s+|his\s+|their\s+|its\s+)?(?P<region>[a-z][a-z'\- ]{1,30}?)(?=\s*[,.!?;]|\s+(?:to|and)\b|\s*$)",
                   re.IGNORECASE)
# Words that are about the whole picture, never a region.
_WHOLE = {"it", "this", "that", "picture", "image", "photo", "pic", "scene", "whole thing", "whole picture",
          "lighting", "light", "colors", "colours", "style", "mood", "vibe", "background colour", "video", "clip",
          "one", "version", "everything", "all"}
# Region words that are really the subject as a whole (inpainting those would be an edit of nearly everything).
_SUBJECT = {"woman", "man", "girl", "guy", "person", "character", "people", "subject", "her", "him", "them"}

# Wording that refers to earlier media without a reply ("make it night", "now give her a hat").
_REFERS = re.compile(
    r"\b(?:make\s+it|make\s+her|make\s+him|make\s+them|change\s+(?:it|her|his|their|the)|fix\s+(?:it|the|her|his)|"
    r"give\s+(?:her|him|them|it)|put\s+(?:her|him|them|it)|turn\s+(?:it|her|him|the)|"
    r"(?:edit|tweak|adjust|update|alter|modify)\s+(?:it|that|this|the\s+(?:last|previous|earlier)|her|his)|"
    r"(?:same|that|this|the\s+last|the\s+previous|the\s+earlier)\s+(?:image|picture|pic|photo|one)|"
    r"now\s+(?:make|change|give|add|remove|put)|"
    r"(?:make|turn|change|edit|fix|recolou?r|crop|brighten|darken)\s+(?:this|that)\b|"
    r"(?:remove|erase|delete|add|put|replace|swap|change|take)\b[^.?!\n]{0,60}?\b(?:from|to|in|on|off|of|into)\s+"
    r"(?:this|that|it|her|him|them|the\s+(?:picture|image|photo|pic))|"
    r"(?:in|on|to|from)\s+this\s+(?:picture|image|photo|pic|one))\b",
    re.IGNORECASE,
)


@dataclass
class EditPlan:
    mode: str              # edit | inpaint | regenerate
    strength: float        # img2img strength for the whole picture (edit) or inside the mask (inpaint)
    region: str = ""       # the region phrase an inpaint masks
    big_change: bool = False
    overridden: str = ""   # why the model's own mode was not used ('' when it was)

    def as_dict(self) -> dict:
        return {"mode": self.mode, "strength": round(float(self.strength), 2), "region": self.region,
                "big_change": bool(self.big_change)}


def asks_regenerate(user_text: str) -> bool:
    """True only when the user explicitly asked for a new picture or clip instead of a change to the old one."""
    return bool(_REGEN.search(user_text or ""))


def refers_to_earlier(user_text: str) -> bool:
    """The wording changes something that is already there ('make it night', 'change her shirt')."""
    return bool(_REFERS.search(user_text or "")) and not asks_regenerate(user_text)


def big_change(user_text: str) -> bool:
    return bool(_BIG.search(user_text or ""))


def composition_change(user_text: str) -> bool:
    """A new person/figure or a new pose or action: the edit has to move the picture a lot more than a recolour."""
    return bool(_COMPOSE.search(user_text or ""))


def _clean_region(text: str) -> str:
    words = re.sub(r"\s+", " ", str(text or "").strip().lower()).strip(" -'")
    words = re.sub(r"^(?:only|just)\s+", "", words)
    words = re.sub(rf"^(?:{_OWNERS})\s+", "", words)
    words = re.sub(r"\s+(?:colou?rs?|shade|tone)$", "", words).strip()
    if not words or words in _WHOLE or words in _SUBJECT:
        return ""
    if len(words.split()) > 5:
        return ""
    return words


def find_region(user_text: str) -> str:
    """The parts of the picture the user names ('change her shirt to red and her hair longer' -> 'shirt, hair'), or ''
    when they mean the whole picture. At most three, comma separated (each is masked on its own and joined)."""
    text = user_text or ""
    found: list[str] = []
    for pattern in (_ONLY, _REGION, _REGION_MAKE, _AND):
        for match in pattern.finditer(text):
            region = _clean_region(match.group("region"))
            if region and region not in found:
                found.append(region)
    return ", ".join(found[:3])


def clamp_strength(value, default: float = DEFAULT_EDIT_STRENGTH) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if number != number or number <= 0:  # NaN or unset
        number = default
    return round(max(EDIT_STRENGTH_RANGE[0], min(EDIT_STRENGTH_RANGE[1], number)), 2)


def decide(user_text: str, *, requested: str = "", region: str = "", base_strength=None,
           has_source: bool = True) -> EditPlan:
    """What to do with an earlier picture or clip: edit (default), inpaint (a named region) or regenerate (only on the
    user's explicit ask). `requested` and `region` are the model's own arguments; the user's wording wins."""
    base = clamp_strength(base_strength)
    want = str(requested or "").strip().lower()
    want = want if want in MODES else ""
    overridden = ""
    if asks_regenerate(user_text):
        return EditPlan(REGENERATE, 1.0, overridden="" if want in ("", REGENERATE) else f"model-{want}")
    if not has_source:
        return EditPlan(REGENERATE, 1.0)
    if want == REGENERATE:
        overridden = "regenerate-not-asked"  # the user didn't ask for a new one: keep the source
    big = big_change(user_text)
    if composition_change(user_text):
        # never an inpaint (the new figure isn't in the picture to mask), and a much stronger edit
        strength = min(COMPOSE_CAP, max(COMPOSE_STRENGTH, base + 0.3))
        if want == INPAINT:
            overridden = overridden or "inpaint-for-new-figure"
        return EditPlan(EDIT, round(strength, 2), big_change=True, overridden=overridden)
    named = find_region(user_text) or (_clean_region(region) if want == INPAINT or region else "")
    if named and not big:
        strength = max(INPAINT_RANGE[0], min(INPAINT_RANGE[1], base + INPAINT_BUMP))
        return EditPlan(INPAINT, round(strength, 2), region=named, overridden=overridden)
    if want == INPAINT and not named:
        overridden = overridden or "inpaint-without-region"
    strength = min(BIG_CHANGE_CAP, base + BIG_CHANGE_BUMP) if big else base
    return EditPlan(EDIT, round(max(base, strength), 2), big_change=big, overridden=overridden)


__all__ = ["DEFAULT_EDIT_STRENGTH", "EDIT", "EDIT_STRENGTH_RANGE", "EditPlan", "INPAINT", "MODES", "REGENERATE",
           "asks_regenerate", "big_change", "clamp_strength", "composition_change", "decide", "find_region", "refers_to_earlier"]
