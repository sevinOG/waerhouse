"""The capabilities section of an agent's system prompt, written fresh each turn from what is really available.

The agent's prompt is its own opening line, the personality text exactly as the user wrote it, and this section.
Nothing here is a fixed list: a tool class that is off, or whose provider isn't available (model not downloaded, no API
key, the chat model can't call tools, a minor's profile) is not mentioned at all, so the model is never told about
something it can't do. It is meant to stay short: a few lines, only the limits that change what the model should ask for.

`describe` inputs are plain dicts (built in rooms.py from the live settings), so this module is text only:

  media: {"image": {"provider", "model"} | None,
          "video": {"provider", "model", "part_s", "max_s", "resolution"} | None}
  audio: {"sfx": {"provider", "model"} | None, "music": {"provider", "model", "max_s"} | None,
          "voice": {"provider", "model"} | None, "lipsync": {"provider", "model", "max_s"} | None}

`provider` is "native" (the agent's own model), "local" (a model on this machine) or "cloud" (a web API).
"""

from __future__ import annotations

_WHO = {"native": "your own model", "local": "on this machine", "cloud": "cloud"}


def _by(item: dict) -> str:
    """' by X' for a provider dict ('' when it says nothing about who makes it)."""
    provider = str(item.get("provider") or "")
    model = str(item.get("model") or "").strip()
    if provider == "native":
        return " by your own model"
    where = _WHO.get(provider, "")
    if model and where:
        return f" by {model} ({where})"
    named = model or where
    return f" by {named}" if named else ""


def _secs(value) -> str:
    return f"{float(value):g} s"


def group_text(name: str, others: list[str], can_done: bool) -> str:
    me = name or "the agent"
    quiet = "call the done tool (or send an empty reply)" if can_done else "send an empty reply"
    return (
        "Other members: " + ", ".join(others) + ". They are separate speakers, not you."
        f" Lines marked (you) are your own earlier messages. Reply only as {me}:"
        " write just your own message, with no name prefix, and never write lines for anyone else."
        " You do not have to answer every message. If a message is addressed to someone else, comes from another"
        f" agent and does not need you, or you have nothing to add, stay silent: {quiet}."
        " That posts nothing and is not an error."
    )


def media_text(media: dict, *, tools: bool = True) -> str:
    image, video = media.get("image"), media.get("video")
    parts = []
    if image:
        parts.append(f"images{_by(image)}")
    if video:
        line = f"video{_by(video)}"
        details = []
        if video.get("part_s"):
            details.append(f"parts of up to {_secs(video['part_s'])}")
        if video.get("resolution"):
            details.append(str(video["resolution"]))
        if video.get("max_s"):
            details.append(f"up to {_secs(video['max_s'])} in all")
        parts.append(line + (": " + ", ".join(details) if details else ""))
    if not tools:
        return ""  # the app makes the media from the request itself; the model has no tool to call
    return (
        "Media (make_media): " + "; ".join(parts) + ". The room shows the result itself. Changes to earlier media are "
        "edits: pass source_media_id (and `region` for one part); mode \"regenerate\" only if they ask for a new one. Never write image markdown or "
        "image URLs yourself. You may call make_media when the user or another member asks, or when you decide to "
        "make something. Never say you will make, generate or retry something unless "
        "you call make_media in that same reply. If make_media says it was blocked or failed, tell the user in one "
        "short sentence and stop; you are not told why a block happened, so never guess, and never blame the user's wording."
    )


def audio_text(audio: dict) -> str:
    sfx, music, voice, lipsync = audio.get("sfx"), audio.get("music"), audio.get("voice"), audio.get("lipsync")
    parts = []
    if sfx:
        parts.append(f"add_audio puts sound on a video from this room{_by(sfx)}: effects and ambience, never speech")
    if music:
        limit = f", {_secs(music['max_s'])} at most" if music.get("max_s") else ""
        parts.append(f"make_music makes a track{_by(music)}{limit}, alone or on a video from this room")
    if voice:
        parts.append(f"add_voice speaks the exact words you give it{_by(voice)}, alone or laid on a video from this room "
                     "from a start second over the clip's own sound (turned down while the voice speaks); a preset "
                     "voice, no voice cloning")
    if lipsync:
        limit = f" up to {_secs(lipsync['max_s'])}" if lipsync.get("max_s") else ""
        how = ("add_voice with lip_sync true does both in one go, or lip_sync matches a clip's own sound"
               if voice else "lip_sync matches a clip's own sound")
        parts.append(f"lip sync redraws the mouth of the face in a clip{limit} to match a voice{_by(lipsync)} ({how}); "
                     "it needs a visible face and takes a few minutes")
    thing = " or ".join(w for w, on in (("sound", sfx), ("music", music), ("a voice or spoken words", voice),
                                        ("lip sync", lipsync)) if on)
    text = (
        "Audio: " + "; ".join(parts) + f". Only when the user asks for {thing}. If another agent posted a video you may "
        "offer in one short line, but make nothing until the user says yes. If it is blocked or fails, say so in one "
        "short sentence and stop."
    )
    if not voice:
        text += (" Nothing here can speak: for a voice, narration or spoken lines say they aren't supported yet (no "
                 "voice model is installed) and offer effects or music instead; never call the tools for it.")
    elif sfx or music:
        text += " Spoken words always go to add_voice, never to add_audio or make_music."
    if voice and not lipsync:
        text += (" Nothing here moves lips: for lip sync say it isn't available (no lip-sync model is set up) and never "
                 "claim the mouth matches the voice.")
    return text


def watch_text(watch: dict) -> str:
    how = "your own vision" if watch.get("vision") == "native" else (
        f"a vision helper ({watch['model']})" if watch.get("model") else "a vision helper")
    heard = " and what is said in it" if watch.get("hears") else ""
    return (f"Watching (watch_video): describes a video in this room over time, with timestamps{heard}, using {how}. "
            "Call it when you need to know what a video shows; it takes a moment, so only when it matters.")


def no_media_text(media_agents: list[str] | None) -> str:
    text = (
        "You cannot create, generate, edit, or send images or video, and you have no image links."
        " Never write image markdown or image URLs or claim you made a picture."
    )
    if media_agents:
        text += " If someone wants media, tell them to ask @" + ", @".join(media_agents) + "."
    return text


def section(name: str = "", *, others: list[str] | None = None, can_done: bool | None = None, tools: bool = True,
            media: dict | None = None, audio: dict | None = None, media_agents: list[str] | None = None,
            show_no_media: bool = False, watch: dict | None = None, swarm: bool = False, act: bool = False,
            files: bool = False) -> str:
    """The whole section ('' when there is nothing to say). Only what is on is written."""
    lines = []
    if media and (media.get("image") or media.get("video")):
        text = media_text(media, tools=tools)
        if text:
            lines.append(text)
    elif show_no_media:
        lines.append(no_media_text(media_agents))
    if audio and tools and (audio.get("sfx") or audio.get("music") or audio.get("voice") or audio.get("lipsync")):
        lines.append(audio_text(audio))
    if watch and tools:
        lines.append(watch_text(watch))
    if (media and (media.get("image") or media.get("video")) and tools) or (
            audio and tools and (audio.get("sfx") or audio.get("music") or audio.get("voice") or audio.get("lipsync"))):
        lines.append("Everything you make passes the app's age and safety checks first; a block is final.")
    if files and tools:
        lines.append(FILES_TEXT)
    if act and tools:
        lines.append(ACT_TEXT)
    if swarm and tools:
        lines.append(SWARM_TEXT)
    if others:
        lines.append(group_text(name, others, bool(others) if can_done is None else bool(can_done and tools)))
    return "\n".join(lines)


FILES_TEXT = (
    "Files: for a small change to an existing file, call files_edit with the exact search_string and its "
    "replacement_string. Use files_write only to create a new file or to replace a whole file. Rewriting a whole "
    "file to change a few lines can lose the rest of the file if the reply is cut off."
)

ACT_TEXT = (
    "When something needs a tool, call it in this same reply instead of announcing it (\"I'll check...\", "
    "\"Let me run...\"): a reply without a tool call ends your turn, so an announced step never happens. When you "
    "are done, say what you did and found."
)

SWARM_TEXT = (
    "Swarm (process_swarm): when the user asks for the swarm, the swarm does the work and you orchestrate it. "
    "Do not write, fix or finish the deliverable yourself when a swarm task fails, unless the user asks you to; "
    "report the swarm's task statuses (accepted, timeout, token_limit, invalid, write_error, cancelled) and the "
    "reasons it gives. Say only what the tool result or a file you read this turn shows. A file read that ends with "
    "a display-limit note was cut by the read tool, not by the worker. Do not end a turn with a promise to check "
    "something later: check it now with your tools, or say plainly what is still unknown."
)
