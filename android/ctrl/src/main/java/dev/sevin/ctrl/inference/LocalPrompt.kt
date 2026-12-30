package dev.sevin.ctrl.inference

/**
 * Local agent prompt. The system text and the request stay byte-identical
 * between steps so llama.cpp can reuse the KV prefix. The changing feed is last.
 */
object LocalPrompt {
    const val SYSTEM = """You control an Android phone. Reply with JSON only. Each feed line is #index flags "text". Tap or type by index. Prefer launch_app, open_url, scroll_to, wait_for. Never type into password fields. When finished use done or reply.
Tools: tap, type, swipe, scroll, global, open_app, launch_app, open_url, download_url, scroll_to, wait_for, wait, screenshot, ask_user, done, reply, diagnostics.
Reply with one JSON object such as {"tool":"tap","index":3} or {"tool":"tap","arguments":{"index":3}}, or an array of up to 5."""

    const val OWN_APP_NOTE =
        "The Waerhouse app is in front and its screen is hidden. Use launch_app, open_app, open_url, or global home yourself if you need another app."

    fun messages(request: String, device: String, feed: String, note: String): List<ChatTurn> {
        val tail = buildString {
            append(device.trim())
            append("\nFEED:\n")
            append(feed)
            if (note.isNotBlank()) {
                append('\n')
                append(note.trim())
            }
        }
        return listOf(
            ChatTurn("system", SYSTEM),
            ChatTurn("user", "REQUEST:\n$request"),
            ChatTurn("user", tail),
        )
    }
}
