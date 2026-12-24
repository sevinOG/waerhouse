"""Short notes for the main tabs. Posted once into the Hero DM, and added to Hero's system prompt.

These describe the window as it works today. They do not promise later screens.
"""

from __future__ import annotations

TABS = ("chat", "agents", "eche", "models", "lab", "settings")

LABELS = {
    "chat": "Chat",
    "agents": "Agents",
    "eche": "Eche",
    "models": "Models",
    "lab": "Lab",
    "settings": "Settings",
}

GUIDES = {
    "chat": "\n".join((
        "This is the Chat tab.",
        "The list on the left is your rooms. Hero's own DM stays off that list.",
        "Open a room to read it and type at the bottom.",
        "Enter sends. Shift+Enter adds a line.",
        "Type @ to mention someone in the room.",
        "The room panel's reply modes include Collaboration, where every agent works on the message together.",
        "+ New room can make a Delegation chat: a Worker does the brief and a Delegator reviews each round.",
        "An Evaluation chat (beaker icon) grades each Worker reply. Only your own message starts a run.",
    )),
    "agents": "\n".join((
        "This is the Agents tab.",
        "Hero is the tile at the top. The list under it is every other agent.",
        "DM on the tile opens Ask Hero over this tab. It does not switch tabs.",
        "Settings on the tile opens Hero's editor.",
        "+ New agent adds someone else.",
    )),
    "eche": "\n".join((
        "This is the Eche tab.",
        "Run and Stop start and stop Eche. DM Eche opens a direct message, like Ask Hero.",
        "Overview, Cogs, Settings, and Feed are the sections on this tab.",
        "Use Waerhouse's runtime for Eche's Ollama slot points that slot at this app's llama-server.",
        "Eche's image check still uses Ollama on 11434, or its cloud checker.",
        "A change to those settings asks you to restart Eche.",
    )),
    "models": "\n".join((
        "This is the Models tab.",
        "Local runtime lists GGUF files, the server build, context, and flash attention.",
        "Show Ollama models is read-only. Copy makes a new file in the models folder.",
        "Media models are the local image, video, and audio downloads.",
        "Save on this tab writes those settings.",
    )),
    "lab": "\n".join((
        "This is the Lab tab.",
        "Merge combines Hugging Face folders on the CPU. Quantize writes a GGUF into the models folder.",
        "Fine-tune is experimental. The default is WSL2 with ROCm and PEFT. Vulkan is the fallback.",
        "Evaluate runs two local GGUF models on the same prompts, one at a time, and you vote.",
        "Adapters exports a LoRA to GGUF or merges it into a base GGUF. You confirm before it starts.",
        "Training makes a graded evaluation chat from one sentence. Its passing replies and thumbs up become fine-tune data.",
        "One Lab job runs at a time. Nothing starts until you confirm.",
    )),
    "settings": "\n".join((
        "This is the Settings tab.",
        "General, Safety, Runs, and Devices are the app settings.",
        "Cloud holds the xAI, Meta, Groq, and OpenRouter keys.",
        "A key box left blank keeps the saved key. The key is never shown again.",
        "Save on this tab writes these settings. Model folders are saved on the Models tab.",
    )),
}


def tab_note(tab: str) -> str:
    """The sentence plus the guide for Hero's system prompt. Empty when `tab` is not a main tab."""
    key = str(tab or "").strip().lower()
    body = GUIDES.get(key)
    if not body:
        return ""
    return f"The owner is on the {LABELS[key]} tab.\n{body}"
