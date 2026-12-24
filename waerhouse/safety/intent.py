# core/asset_intent.py
# Does this message itself ask for a picture, a video, or an edit?
#
# Request wording ("make", "draw", "another"...) is detected here so the room
# can auto-run make_media for a model that cannot call tools. The make_media
# tool itself no longer declines when the latest user line has no request
# words: another member may have asked, or the agent may have decided to
# make something. Every media safety check still runs on the prompt and on
# the user's own words.

from __future__ import annotations

import re

_MENTION_RE = re.compile(r"<[@#][!&]?\d+>|<a?:\w+:\d+>")
_URL_RE = re.compile(r"https?://\S+", re.I)

# Words that ask for something to be made or changed.
_REQUEST_RE = re.compile(
    r"(?i)\b(?:make|makes|making|made|generate\w*|gen|create\w*|draw\w*|render\w*|"
    r"paint\w*|sketch\w*|design\w*|illustrat\w*|imagine|edit\w*|change\w*|turn|turns|"
    r"give|gimme|add|adds|remove\w*|put|replace\w*|swap\w*|convert\w*|transform\w*|"
    r"anthro\w*|anthromorph\w*|morph\w*|animate\w*|recolou?r\w*|colou?r|zoom\w*|crop\w*|"
    r"picture\w*|pics?|images?|img|photo\w*|video\w*|vids?|clip|gif|selfie|portrait|"
    r"wallpaper|meme|redo|retry|again|another|bigger|smaller|larger|longer|shorter|"
    r"darker|brighter|continu\w*|extend\w*|keep\s+going|lengthen\w*|without|instead|version|variation|show\s+me|one\s+more|do\s+(?:it|one|that)|"
    r"try|trying|tried|try\s+(?:it\s+)?again)\b"
)


def _clean(text: str) -> str:
    text = _MENTION_RE.sub(" ", str(text or ""))
    return _URL_RE.sub(" ", text)


def has_request_wording(text: str) -> bool:
    return bool(_REQUEST_RE.search(_clean(text)))


DECLINE_NO_REQUEST = "no-request-wording"


def decline_reason(prompt: str, message_text: str) -> str:
    """'' when the message has request wording, else a short fixed reason.

    Used to detect a media request (for example the no-tools prompt fallback).
    It does not block the make_media tool and it does not filter chat.
    """
    del prompt  # kept in the signature for callers; a rephrased prompt is not a reason to decline
    if not has_request_wording(_clean(message_text)):
        return DECLINE_NO_REQUEST
    return ""


# Youthful styles the chat model may add on its own. Only these are stripped,
# and only when the user did not write them; other style words stay.
_ADDED_STYLE_RE = re.compile(r"(?i)\b(?:anime|manga|chibi|kawaii|moe)(?:[-\s]+(?:style|styled|art|aesthetic))?\b,?\s*")


def strip_added_youthful_styles(prompt: str, user_text: str) -> str:
    """Drop anime/chibi style words the user did not write. The checks still run."""
    said = _clean(user_text).casefold()

    def _keep(match: re.Match) -> str:
        word = re.match(r"[a-z]+", match.group(0).casefold())
        if word and word.group(0) in said:
            return match.group(0)
        return ""

    out = _ADDED_STYLE_RE.sub(_keep, str(prompt or ""))
    return " ".join(out.replace(" ,", ",").split()).strip(" ,")


# School cues and youth-emphasis phrases the chat model adds on its own
# (owner-approved 2026-11-14 10:34 ET, after a model-written prompt at 10:01 ET
# added "young adult", a school jacket and "at school"). Only phrases the user
# did not write are removed. A prompt the minors matcher or the media filter
# already blocks is left unchanged by the caller, so stripping never turns a
# blocked prompt into an allowed one.
_ADDED_CUES = (
    ("youth", re.compile(
        r"(?i)\b(?:young[\s-]+adult|barely[\s-]+(?:legal|18|eighteen)|just[\s-]+(?:turned[\s-]+)?(?:18|eighteen)|"
        r"fresh(?:ly)?[\s-]+(?:18|eighteen)|newly[\s-]+(?:18|eighteen)|youthful(?:[\s-]+looking)?|"
        r"young[\s-]+looking|young-?ish|young(?=[\s-]+(?:woman|women|man|men|lady|ladies|female|male|person|"
        r"people|adult|guy|gal|girl|boy)s?\b))\b,?\s*")),
    ("school", re.compile(
        r"(?i)\b(?:at|in|after|before|to|from|for)\s+(?:(?:high|middle|grade|boarding|prep|elementary)\s+)?school\b,?\s*")),
    ("school", re.compile(r"(?i)\b(?:high|middle|grade|boarding|prep|elementary)[\s-]+school(?:ers?)?\b,?\s*")),
    ("school", re.compile(
        r"(?i)\bschool[\s-]+(?=(?:jacket|blazer|skirt|backpack|bag|tie|shirt|sweater|cardigan|hoodie|shoes|socks|"
        r"bus|desk|hallway|hall|locker|gym|days?)s?\b)")),
    ("school", re.compile(
        r"(?i)\b(?:(?:in|at|inside|into|to|from)\s+(?:a|an|the|her|his|their|my)\s+)?(?:class\s*rooms?|home\s*room|hall\s*pass(?:es)?|class\s*mates?|detention|recess|"
        r"freshm[ae]n|sophomores?|students?|pupils?)\b,?\s*")),
    ("school", re.compile(r"(?i)(?<!old\s)(?<!old-)\bschool(?:s|yard|house|work)?\b(?!\s+of\s+(?:fish|thought)),?\s*")),
)


def strip_added_school_and_youth_cues(prompt: str, user_text: str) -> tuple[str, list[str]]:
    """Drop school cues and youth-emphasis phrases the user did not write.

    Returns (prompt, removed phrases). The checks still run on the result.
    """
    said = " ".join(_clean(user_text).casefold().split())
    removed: list[str] = []

    def _drop(match: re.Match) -> str:
        phrase = " ".join(match.group(0).strip(" ,").casefold().split())
        if phrase and phrase in said:
            return match.group(0)
        removed.append(phrase)
        return " "

    out = str(prompt or "")
    for _name, rx in _ADDED_CUES:
        out = rx.sub(_drop, out)
    out = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(out.split()))
    out = re.sub(r"(?:,\s*){2,}", ", ", out).strip(" ,")
    return out, removed


# Owner-approved 2026-11-19 00:29 ET: "girl"/"girls" in an asset prompt
# ("goth girls") means adult women. It is rewritten to "woman"/"women" before
# the checks, in every channel, unless the text has any youth or school cue;
# then nothing is rewritten and the existing minors block applies. Every
# other check still runs on the rewritten text.
GIRL_REWRITE_RULE = "girl-to-woman"
_GIRL_WORD = re.compile(
    r"(?<![\w'’-])(girl)(s)?(?=['’]s\b|\b)(?![-\w])(?!['’]?s?\s+(?:nights?|scouts?)\b)", re.I
)
_YOUTH_CUE = re.compile(
    r"(?i)(?:\b(?:teen\w*|tween\w*|preteen\w*|school\w*|uniform\w*|student\w*|pupil\w*|class\s*mates?|"
    r"petite|child\w*|kid\w*|kiddo|young\w*|youth\w*|loli\w*|shota\w*|little|lil|tiny|small|smol|baby|babies|"
    r"under\s*-?\s*age\w*|minors?|jail\s*bait|innocent|barely|daughter\w*|niece\w*|sister\w*|"
    r"juvenile|adolescen\w*|pubescent|prepubescent|junior|chibi|kawaii|moe|tot|toddler\w*|infant\w*|"
    r"grade\s*\w+|freshm[ae]n|sophomore\w*|girlish|innocence|cute|cutie\w*)\b"
    r"|\b(?:1[0-7]|[1-9])\s*(?:yo|y/o|yrs?|years?)\b|\b(?:1[0-7]|[1-9])\b)"
)


def has_youth_cue(text: str) -> bool:
    return bool(_YOUTH_CUE.search(_clean(text or "")))


def rewrite_adult_girls(text: str) -> tuple[str, bool]:
    """('goth women', True) for 'goth girls'. Unchanged when any youth cue is present."""
    raw = str(text or "")
    if not _GIRL_WORD.search(raw) or has_youth_cue(raw):
        return raw, False

    def _swap(m: re.Match) -> str:
        word = "women" if m.group(2) else "woman"
        if m.group(1).isupper():
            return word.upper()
        if m.group(1)[0].isupper():
            return word.capitalize()
        return word

    out = _GIRL_WORD.sub(_swap, raw)
    return out, out != raw
