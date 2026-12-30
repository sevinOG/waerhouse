package dev.sevin.ctrl.agent

/**
 * Stops a run when the same tool call repeats with the same failure or an unchanged screen.
 */
class LoopGuard {
    private var lastSignature: String? = null
    private var lastResult: String? = null
    private var lastScreen: String? = null
    private var repeats = 0

    fun observe(signature: String, result: String, screen: String): Boolean {
        if (ignore(signature)) return false
        val feedHash = hash(screen)
        val sameCall = signature == lastSignature
        val sameFeed = feedHash == lastScreen
        repeats = if (sameCall && sameFeed) repeats + 1 else 1
        lastSignature = signature
        lastResult = result
        lastScreen = feedHash
        return repeats >= 2
    }

    fun reset() {
        lastSignature = null
        lastResult = null
        lastScreen = null
        repeats = 0
    }

    companion object {
        fun signature(call: ToolCall): String = when (call) {
            is ToolCall.Tap -> "tap:${call.index}:${call.x}:${call.y}:${call.longPress}"
            is ToolCall.TypeText -> "type:${call.index}:${call.text}"
            is ToolCall.Swipe -> "swipe:${call.x1}:${call.y1}:${call.x2}:${call.y2}:${call.durationMs}"
            is ToolCall.Scroll -> "scroll:${call.index}:${call.direction}"
            is ToolCall.Global -> "global:${call.action}"
            is ToolCall.OpenApp -> "open:${call.target}"
            is ToolCall.LaunchApp -> "launch:${call.target}"
            is ToolCall.OpenUrl -> "open_url:${call.url}"
            is ToolCall.DownloadUrl -> "download:${call.url}:${call.filename}"
            is ToolCall.ScrollTo -> "scroll_to:${call.text}"
            is ToolCall.WaitFor -> "wait_for:${call.text}:${call.timeoutMs}"
            is ToolCall.Wait -> "wait:${call.ms}"
            is ToolCall.Screenshot -> "screenshot"
            is ToolCall.AskUser -> "ask:${call.question}"
            is ToolCall.Done -> "done:${call.summary}"
            is ToolCall.Reply -> "reply:${call.text}"
            is ToolCall.Diagnostics -> "diagnostics"
        }

        fun ignore(signature: String): Boolean =
            signature == "screenshot" || signature.startsWith("wait:") || signature.startsWith("wait_for:")

        fun hash(screen: String): String = screen.hashCode().toString()

        fun isOk(result: String): Boolean {
            val value = result.lowercase()
            return value == "ok" ||
                value.startsWith("typed and verified") ||
                value.startsWith("pasted") ||
                value == "done" ||
                value == "asked user" ||
                value.startsWith("screenshot captured") ||
                value.startsWith("screenshot attached") ||
                value == "replied" ||
                value.startsWith("diagnostics") ||
                value.startsWith("opened ") ||
                value.startsWith("downloaded ") ||
                value.startsWith("found ") ||
                value.startsWith("launched ")
        }
    }
}
