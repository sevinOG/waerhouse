"""When may an agent add sound to a video? Only when the user asked for it. Pure text rules, enforced in code.

* The agent that makes a video does only what it was told: no sound unless the user asked for sound.
* An agent that has an audio model and sees a video (anyone's) may OFFER sound in one short line, and must not make it
  until a user message after that video asks for sound, or says yes to an offer of it.
`check_consent` is what the add_audio tool consults before any job is queued, so a model that ignores its instructions
still can't generate. `turn_hint` is the plain-words instruction an audio agent gets each turn.
"""

from __future__ import annotations

import re

_AUDIO_WORD = (r"(?:audio|sound(?:s|track|scape)?|sfx|foley|dub(?:bing|bed)?|ambien(?:ce|t)|noises?|"
               r"voices?|voice-?overs?|narrat\w*|speech|dialogue|dialog|vocals?)")
_MUSIC_WORD = r"(?:music|songs?|tunes?|jingles?|soundtrack|audio|beats?|melody|melodies|score|singing|vocals?)"

# Spoken words (a voice saying something). `_STRONG` words name speech by themselves; the weak ones (say, line, talk) only
# count with a strong word, a quoted line, or "make him say".
_STRONG = (r"(?:voice(?:s|-?overs?)?|narrat\w*|speech|speak(?:ing)?|spoken|dialogue|dialog|tts|text-to-speech|"
           r"read\s+(?:it\s+)?(?:out|aloud))")
_DO_VERB = (r"(?:add|put|give|make|have|having|let|try|trying|do|get|want|need|record|include|use|dub|generate|create|"
            r"can\s+you|could\s+you|would\s+you|please|insert|play)")
_QUOTE = "[\\\"\u201c\u201d]"
_FOLLOW_UP = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|now|and|so|then|well|hmm+|alright)\W+)*(?:tr[yu]|t+y|tyr|retry|again|once\s+more|just|instead|"
    r"how\s+about|what\s+about|or\s+(?:maybe|just)|maybe|rather|actually)\b",
    re.IGNORECASE,
)
_SPEECH = re.compile(
    rf"(?:\b{_DO_VERB}\b[\w\s,'-]{{0,50}}?\b(?:a\s+|an\s+|some\s+|the\s+|his\s+|her\s+)?(?:\w+\s+){{0,2}}{_STRONG}\b"
    rf"|\b(?:female|male|woman'?s|man'?s|girl|boy|robot|child|narrator)\s+voice\b"
    rf"|\bvoice\b[\w\s,'-]{{0,20}}?\b(?:say|says|saying|speak\w*|read\w*|tell\w*|sing\w*)\b"
    rf"|\b(?:say|says|saying)\b[^\n]{{0,8}}{_QUOTE}"
    rf"|\b(?:make|let|have)\s+(?:him|her|it|them|the\s+\w+)\s+(?:say|speak|talk)\b"
    rf"|\bnarrat(?:e|ing)\s+(?:this|it|the|that|my|a)\b"
    rf"|\blines?\s+(?:saying|of\s+dialogue|that\s+says))",
    re.IGNORECASE,
)


class _Words:
    """The three patterns that depend on which words name the thing being asked for."""

    def __init__(self, word: str):
        self.word = word
        # "no sound", "without audio", "don't add sound", "keep it silent", "mute"
        self.negative = re.compile(
            rf"\b(?:no|without|skip|never|not?\s+(?:any|the)?|don'?t|do\s+not|dont|stop|keep\s+it)\b[\w\s,'-]{{0,24}}?\b{word}\b"
            r"|\b(?:silent|silence|muted?|mute\s+it)\b",
            re.IGNORECASE,
        )
        self.asks = re.compile(
            rf"(?:\b(?:add|put|give|make|generate|create|include|record|score|want|need|get|bring|apply|try|do|can\s+you|could\s+you|"
            rf"would\s+you|please|let'?s|lets|compose|write)\b[\w\s,'-]{{0,40}}?\b{word}\b"
            rf"|\bwith\s+(?:some\s+|the\s+|matching\s+)?{word}\b"
            rf"|\b{word}\b[\w\s,'-]{{0,24}}?\b(?:for|to|on|over)\s+(?:it|that|this|the|my|his|her|their)\b"
            rf"|\bmake\s+(?:it|that|this)\s+(?:noisy|loud|sound)\b)",
            re.IGNORECASE,
        )
        self.offer = re.compile(rf"\b{word}\b", re.IGNORECASE)


_LIP = r"(?:lip[\s-]?sync\w*|lips?|mouths?)"


class _LipWords:
    """The same three patterns for lip sync ("lip sync it", "sync the lips", "match the mouth to the voice")."""

    def __init__(self):
        self.word = _LIP
        self.negative = re.compile(
            rf"\b(?:no|without|skip|never|not?\s+(?:any|the)?|don'?t|do\s+not|dont|stop)\b[\w\s,'-]{{0,24}}?\b"
            rf"(?:lip[\s-]?sync\w*|sync\w*\s+(?:the\s+|her\s+|his\s+|their\s+)?(?:lips?|mouths?))\b",
            re.IGNORECASE,
        )
        self.asks = re.compile(
            r"\blip[\s-]?sync\w*"
            r"|\b(?:sync|synch|match|line\s+up|align|animate)\w*\b[\w\s,'-]{0,30}?\b(?:lips?|mouths?)\b"
            r"|\b(?:lips?|mouths?)\b[\w\s,'-]{0,30}?\b(?:sync\w*|synch\w*|match\w*|line\s+up|in\s+time\s+with|"
            r"move\s+(?:with|to)\s+(?:the\s+)?(?:voice|words|line))",
            re.IGNORECASE,
        )
        self.offer = re.compile(r"\blip[\s-]?sync\w*|\b(?:sync|match)\w*\b[\w\s,'-]{0,30}?\b(?:lips?|mouths?)\b",
                                re.IGNORECASE)


_WORDS = {"sfx": _Words(_AUDIO_WORD), "music": _Words(_MUSIC_WORD), "lipsync": _LipWords()}
# Sounds that are not a voice: what add_audio makes. Used when one message asks for a voice line AND effects.
_EFFECTS = _Words(r"(?:audio|sound(?:s|scape)?|sfx|foley|ambien(?:ce|t)|noises?|(?:sound\s+)?effects?|footsteps?|"
                  r"whoosh\w*|explosions?|bangs?|thuds?)")
_QUOTED = re.compile(r"[\"\u201c][^\"\u201d]{0,400}[\"\u201d]")


def asks_for_speech(text: str) -> bool:
    """The text wants a voice to say something ("add a female voice saying ...", "narration", "make him speak")."""
    text = text or ""
    return bool(_SPEECH.search(text)) and not _negated(text, "sfx")


def asks_for_effects_too(text: str) -> bool:
    """A message that asks for a voice line ALSO asks for sound effects ("add footstep sounds and a voice saying hi"):
    the spoken part and any quoted words taken out, what is left still asks for sound. Then add_audio may run for the
    effects while add_voice speaks the line."""
    rest = _QUOTED.sub(" ", text or "")
    if _negated(rest, "sfx") and not _EFFECTS.asks.search(_EFFECTS.negative.sub(" ", rest)):
        return False
    for part in re.split(r"[,;]|\b(?:and|then|plus|also|with)\b", rest, flags=re.IGNORECASE):
        if part.strip() and not _SPEECH.search(part) and not _negated(part, "sfx"):
            if _EFFECTS.asks.search(part) or re.search(r"\b(?:sound\s*effects?|sfx|foley|footsteps?)\b", part, re.I):
                return True
    return False


def follows_up(text: str) -> bool:
    """A short follow-up opener ("try just ...", "ok try again", "instead ...")."""
    return bool(_FOLLOW_UP.match(text or ""))


def _w(kind: str) -> _Words:
    if kind == "lipsync":
        return _WORDS["lipsync"]
    return _WORDS["music" if kind == "music" else "sfx"]


def asks_for_lipsync(text: str) -> bool:
    """The text asks for the lips to be synced to a voice ("lip sync it", "match her mouth to the line")."""
    text = text or ""
    words = _WORDS["lipsync"]
    if not words.asks.search(text):
        return False
    return not words.negative.search(text) or bool(words.asks.search(re.sub(words.negative, " ", text)))


_YES = re.compile(
    r"^\W*(?:yes|yeah|yep|yup|sure|ok(?:ay)?|please(?:\s+do)?|go\s+(?:ahead|for\s+it)|do\s+it|sounds?\s+good|"
    r"sounds?\s+great|that\s+would\s+be\s+(?:great|nice|good|cool)|yes\s+please|absolutely|definitely|let'?s\s+(?:do\s+it|go)|"
    r"why\s+not|go\s+on|add\s+it|do\s+that|that'?s\s+fine)\b[\w\s,.!'-]{0,40}$",
    re.IGNORECASE,
)
_OFFER_FORM = re.compile(
    r"\?|\b(?:want\s+me|shall\s+i|should\s+i|would\s+you\s+like|do\s+you\s+want|i\s+(?:can|could)|let\s+me\s+know|"
    r"if\s+you(?:'d|\s+would)\s+like)\b",
    re.IGNORECASE,
)

WORD_LIMIT = 8  # an offer is only made while the video is among the last rows of the chat


def _negated(text: str, kind: str = "sfx") -> bool:
    return bool(_w(kind).negative.search(text or ""))


def asks_for_audio(text: str, kind: str = "sfx") -> bool:
    """The text asks for sound (kind "sfx") or music (kind "music") to be added or made, and doesn't say not to."""
    text = text or ""
    if kind in ("sfx", "voice") and asks_for_speech(text):
        return True  # spoken words are a request about sound too (add_audio hands them to add_voice, or says it can't)
    if kind == "voice":
        return False  # only a request for speech counts for the voice tool
    return bool(_w(kind).asks.search(text)) and not _negated(text, kind)


def declines_audio(text: str, kind: str = "sfx") -> bool:
    words = _w(kind)
    return _negated(text, kind) and not bool(words.asks.search(re.sub(words.negative, " ", text or "")))


def approves(text: str) -> bool:
    """A short yes ("sure, go ahead"). Counts only right after an offer (see check_consent)."""
    return bool(_YES.match((text or "").strip()))


def mentions_audio(text: str, kind: str = "sfx") -> bool:
    """An agent line that offers or asks about sound or music ("Want me to add sound to that?")."""
    text = text or ""
    return bool(_w(kind).offer.search(text)) and bool(_OFFER_FORM.search(text))


def _is_user(row: dict) -> bool:
    return str(row.get("role") or "") == "user" and str(row.get("kind") or "chat") in ("chat", "media", "")


def _is_agent_text(row: dict) -> bool:
    return str(row.get("role") or "") == "agent" and str(row.get("kind") or "") == "chat" and bool(row.get("text"))


def video_row(rows: list[dict], media_id: str) -> int:
    for index, row in enumerate(rows):
        if str(row.get("media_id") or "") == str(media_id):
            return index
    return -1


def _layer_kind(row: dict) -> str:
    if row.get("media_lipsync"):
        return "lipsync"
    if row.get("media_music"):
        return "music"
    if row.get("media_voice"):
        return "voice"
    return "sfx"


def audio_exists_for(rows: list[dict], media_id: str, *, kind: str = "", run_id: str = "") -> str:
    """The media id of a version of this clip that already has sound added (made by add_audio), or ''.

    `kind` ("sfx", "music", "voice") counts only a version that got that same layer; `run_id` only one made in that
    run (the same request): a second, different layer, or the same layer asked for again later, is not a repeat."""
    for row in rows:
        if str(row.get("audio_of") or "") != str(media_id) or not row.get("media_id"):
            continue
        if kind and _layer_kind(row) != kind:
            continue
        if run_id and str(row.get("run_id") or "") != str(run_id):
            continue
        return str(row["media_id"])
    return ""


def check_consent(rows: list[dict], media_id: str, *, run_id: str = "", user_text: str = "",
                  kind: str = "sfx") -> tuple[bool, str]:
    """(allowed, reason). Allowed only when a user message after the video asked for sound, or said yes to an offer.

    The newest such message decides: "no sound please" after an earlier "add sound" withdraws it. A clip made in this
    very run (the request that started the run asked for a video with sound) is judged by that request."""
    index = video_row(rows, media_id)
    if index < 0:
        return False, "not-found"
    video = rows[index]
    after = rows[index:]
    messages: list[tuple[str, str]] = []  # (who, text) in order; the offers decide whether a "yes" counts
    if run_id and str(video.get("run_id") or "") == str(run_id) and user_text:
        messages.append(("user", user_text))  # the request that started the run came before the clip it made
    if _is_user(video) and video.get("text"):
        messages.append(("user", str(video.get("text"))))
    for row in after[1:]:
        if _is_user(row) and row.get("text"):
            messages.append(("user", str(row["text"])))
        elif _is_agent_text(row):
            messages.append(("agent", str(row["text"])))
    offered = False
    verdict: tuple[bool, str] | None = None
    for who, text in messages:
        if who == "agent":
            if mentions_audio(text, kind):
                offered = True
            continue
        if declines_audio(text, kind):
            verdict = (False, "declined")
        elif kind == "sfx" and asks_for_speech(text) and not asks_for_effects_too(text):
            verdict = (False, "speech")  # a voice saying words: add_audio can't (the newest message decides)
        elif asks_for_audio(text, kind):
            verdict = (True, "asked")
        elif offered and approves(text):
            verdict = (True, "approved")
        elif verdict is not None and verdict[1] in ("asked", "approved", "speech") and follows_up(text) and len(text) <= 160:
            pass  # "ok try again", "try just ...": a follow-up on the same audio topic keeps the request alive
    if verdict is None:
        return False, "no-request"
    return verdict


def music_consent(rows: list[dict], user_text: str) -> tuple[bool, str]:
    """(allowed, reason) for music that isn't tied to a video: the message that started this run asks for music, or is
    a short yes to the newest agent line that offered it. Nothing else counts, whatever the model was told."""
    if declines_audio(user_text, "music"):
        return False, "declined"
    if asks_for_speech(user_text) and not asks_for_audio(user_text, "music"):
        return False, "speech"
    if asks_for_audio(user_text, "music"):
        return True, "asked"
    if approves(user_text):
        for row in reversed(rows[-8:]):
            if _is_agent_text(row):
                if mentions_audio(str(row.get("text") or ""), "music"):
                    return True, "approved"
                break
    return False, "no-request"


def voice_consent(rows: list[dict], user_text: str) -> tuple[bool, str]:
    """(allowed, reason) for a voice line that isn't tied to a video: the message that started this run asks for speech,
    or is a short yes to the newest agent line that offered it."""
    if declines_audio(user_text, "voice"):
        return False, "declined"
    if asks_for_speech(user_text):
        return True, "asked"
    if approves(user_text):
        for row in reversed(rows[-8:]):
            if _is_agent_text(row):
                if mentions_audio(str(row.get("text") or ""), "voice"):
                    return True, "approved"
                break
    return False, "no-request"


def lipsync_consent(rows: list[dict], media_id: str, *, run_id: str = "", user_text: str = "") -> tuple[bool, str]:
    """(allowed, reason) for syncing lips on a clip: a user message after the clip asked for lip sync, or said yes to an
    offer of it (the same rules as sound: the agent that made the clip does only what it was told)."""
    if declines_audio(user_text, "lipsync"):
        return False, "declined"
    if user_text and asks_for_lipsync(user_text):
        return True, "asked"
    allowed, why = check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="lipsync")
    if why == "not-found" and user_text and approves(user_text):
        for row in reversed(rows[-8:]):
            if _is_agent_text(row):
                if mentions_audio(str(row.get("text") or ""), "lipsync"):
                    return True, "approved"
                break
    return allowed, why


def newest_video(rows: list[dict], kinds: dict[str, str]) -> int:
    for index in range(len(rows) - 1, -1, -1):
        media_id = str(rows[index].get("media_id") or "")
        if media_id and kinds.get(media_id) == "video":
            return index
    return -1


def _speech_hint(voice: bool, media_id: str) -> str:
    if voice:
        on = f'on the video (media id {media_id}) with media_id "{media_id}"' if media_id else "on its own (no media_id)"
        return (
            f"The user asked for spoken words. Call add_voice {on}, with text set to the exact words they want said "
            "(no stage directions) and start set to the second they named (leave it out for the start). It makes a "
            "voice line; on a video it goes over the clip's own sound, which is turned down while the voice speaks. "
            "Then tell the user in one short line."
        )
    return (
        "The user asked for spoken words (a voice saying something). Spoken lines aren't supported yet: no voice model "
        "is installed, and the sound model makes effects and ambience, not speech. Do NOT call add_audio or make_music "
        "for it. Tell the user so in one short line and offer sound effects or music instead."
    )


def _lipsync_hint(rows: list[dict], index: int, user_text: str, *, voice: bool, lipsync: bool) -> str:
    """The user asked for lip sync this turn."""
    words = asks_for_speech(user_text) and bool(re.search(_QUOTE + r"|\b(?:say|says|saying)\b", user_text or ""))
    if index < 0:
        return ("The user asked for lip sync, but there is no video in this chat to sync. Say so in one short line and "
                "make nothing.")
    media_id = str(rows[index]["media_id"])
    if not lipsync:
        text = ("The user asked for lip sync. Lip sync isn't available to you: no lip-sync model is selected and "
                "downloaded in your Audio tools (Edit agent > Audio tools > Lip sync, then its Download button). Do NOT "
                "call any tool for the lip sync itself; tell the user that in one short line.")
        if words and voice:
            text += (f' You can still make the voice they asked for: call add_voice with media_id "{media_id}" and the '
                     "exact words (no lip sync).")
        return text
    if words and voice:
        return (f'The user asked for spoken words with lip sync. Call add_voice with media_id "{media_id}", text set to '
                "the exact words they want said, start set to the second they named (leave it out for the start), and "
                "lip_sync true. The voice is made, the mouth of the face in the clip is redrawn to match it, and the "
                "voice goes over the clip's own sound. It takes a few minutes. Then tell the user in one short line.")
    return (f'The user asked for lip sync. Call lip_sync with media_id "{media_id}": the mouth of the face in that clip '
            "is redrawn to match the clip's own sound (best when that sound is mostly a voice, e.g. a clip add_voice "
            "made). It takes a few minutes. Then tell the user in one short line.")


def turn_hint(rows: list[dict], kinds: dict[str, str], *, agent_id: str, agent_name: str, run_id: str = "",
              user_text: str = "", description: str = "", sfx: bool = True, music: bool = False,
              voice: bool = False, lipsync: bool = False) -> str:
    """What an agent with audio tools is told this turn about the newest video ('' = nothing to say). `sfx` and `music`
    say which of the two it really has; the other is never mentioned."""
    index = newest_video(rows, kinds)
    if (sfx or music or voice or lipsync) and asks_for_lipsync(user_text) and not declines_audio(user_text, "lipsync"):
        return _lipsync_hint(rows, index, user_text, voice=voice, lipsync=lipsync)
    if lipsync and index >= 0 and approves(user_text):
        for row in reversed(rows[index + 1:][-8:]):
            if _is_agent_text(row):
                if str(row.get("speaker_id") or "") == agent_id and mentions_audio(str(row.get("text") or ""), "lipsync"):
                    media_id = str(rows[index]["media_id"])
                    return (f'The user said yes to lip sync. Call lip_sync with media_id "{media_id}" (the mouth is '
                            "redrawn to match the clip's own sound). It takes a few minutes. Then tell the user in one "
                            "short line.")
                break
    if index < 0:
        if (sfx or music or voice) and asks_for_speech(user_text) and not declines_audio(user_text, "voice"):
            return _speech_hint(voice, "")  # a spoken line with no video in question
        return ""
    if not (sfx or music or voice):
        return ""
    row = rows[index]
    media_id = str(row["media_id"])
    if asks_for_speech(user_text) or check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="sfx")[1] == "speech":
        if voice and check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="voice")[0]:
            if sfx and asks_for_effects_too(user_text):
                return ("The user asked for sound effects AND spoken words. First call add_audio with media_id "
                        f'"{media_id}" for the effects (their words for which sounds), then add_voice on the clip that '
                        "makes (its new media id), with text set to the exact words. Both layers stay; then tell the "
                        "user in one short line.")
            return _speech_hint(True, media_id)
        if not voice:
            return _speech_hint(False, media_id)
    if row.get("media_audio") or audio_exists_for(rows, media_id):
        return ""  # it has sound (or already got it): nothing to add
    author = str(row.get("speaker_name") or "someone")
    mine = str(row.get("speaker_id") or "") == agent_id
    clip = f' (about: "{description}")' if description else ""
    if sfx and check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="sfx")[0]:
        return (
            f"The user asked for sound on the video {author} posted (media id {media_id}){clip}. Call add_audio with "
            f"media_id \"{media_id}\". Leave prompt out unless the user said which sounds they want (then use their "
            f"words): the clip is watched and the sounds are worked out from it. Then tell the user in one short line."
        )
    if music and check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="music")[0]:
        return (
            f"The user asked for music on the video {author} posted (media id {media_id}){clip}. Call make_music with "
            f"media_id \"{media_id}\" and a prompt describing the music they want (their words if they gave any). "
            f"Then tell the user in one short line."
        )
    what = " or ".join(w for w, on in (("sound", sfx), ("music", music)) if on)
    tools = " or ".join(t for t, on in (("add_audio", sfx), ("make_music", music)) if on)
    if mine:
        return (
            f"You made the video above (media id {media_id}). You add {what} only when the user asks for it. They "
            f"did not: do not call {tools} and do not offer it."
        )
    first = "sfx" if sfx else "music"
    if check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind=first)[1] == "declined" and not (
            sfx and music and check_consent(rows, media_id, run_id=run_id, user_text=user_text, kind="music")[1] != "declined"):
        return ""  # the user said no: say nothing about it
    if index < len(rows) - WORD_LIMIT:
        return ""  # an old video: not worth raising again
    if any(r.get("speaker_id") == agent_id and _is_agent_text(r)
           and (mentions_audio(str(r.get("text") or "")) or mentions_audio(str(r.get("text") or ""), "music"))
           for r in rows[index + 1:]):
        return (
            f"You already offered {what} for {author}'s video (media id {media_id}). Don't offer again and "
            f"don't call {tools} until the user says yes."
        )
    return (
        f"{author} posted a video (media id {media_id}) with no sound{clip}. You could add {what} to it, but you do not "
        "do that unless the user asks or says yes. If it fits the conversation you may offer in ONE short line "
        f"(for example: \"Want me to add {what} to that?\"). Do not call {tools} now, and never make it before the "
        "user agrees."
    )


SPEECH_UNSUPPORTED = (
    "Not made: spoken lines aren't supported yet (no voice model is installed), and the sound model makes effects and "
    "ambience, not speech. Tell the user that in one short line and offer sound effects or music instead. Do not call "
    "add_audio or make_music for spoken words.")
SPEECH_USE_VOICE = ("Not made with this tool: add_audio makes effects and ambience, not speech. The user asked for spoken "
                    "words: call add_voice instead, with text set to the exact words.")
SPEECH_NOTICE = "Spoken lines aren't supported yet (no voice model installed). I can add sound effects or music instead."


def refusal_text(reason: str, kind: str = "sfx") -> str:
    """What the tool tells the model when it is not allowed to run (no user-facing error is shown for this)."""
    if kind == "lipsync":
        if reason == "declined":
            return "Not made: the user said they don't want lip sync. Don't do it and don't offer again."
        return ("Not made: the user has not asked for lip sync on this video. Do not run it. If it fits, ask in ONE "
                "short line whether they would like the lips synced to the voice, then wait for them to say yes.")
    if reason == "speech":
        return SPEECH_UNSUPPORTED
    if kind == "voice":
        if reason == "declined":
            return "Not made: the user said they don't want a voice. Don't make it and don't offer again."
        return ("Not made: the user has not asked for a voice or spoken words. Do not generate it. If it fits, ask in "
                "ONE short line whether they would like a voice line, then wait for them to say yes.")
    if kind == "music":
        if reason == "declined":
            return "Not made: the user said they don't want music. Don't make it and don't offer again."
        return ("Not made: the user has not asked for music. Do not generate it. If it fits, ask in ONE short line "
                "whether they would like music, then wait for them to say yes.")
    if reason == "declined":
        return ("Not made: the user said they don't want sound on this video. Don't add it and don't offer again.")
    return ("Not made: the user has not asked for sound on this video. Do not generate it. If it fits, ask in ONE "
            "short line whether they would like sound added, then wait for them to say yes.")
