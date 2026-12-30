package dev.sevin.ctrl.agent

sealed class ToolCall {
    abstract val name: String

    data class Tap(
        val index: Int? = null,
        val x: Int? = null,
        val y: Int? = null,
        val longPress: Boolean = false,
    ) : ToolCall() {
        override val name: String = "tap"
    }

    data class TypeText(
        val text: String,
        val index: Int? = null,
    ) : ToolCall() {
        override val name: String = "type"
    }

    data class Swipe(
        val x1: Int,
        val y1: Int,
        val x2: Int,
        val y2: Int,
        val durationMs: Int = 300,
    ) : ToolCall() {
        override val name: String = "swipe"
    }

    data class Scroll(
        val index: Int? = null,
        val direction: String = "down",
    ) : ToolCall() {
        override val name: String = "scroll"
    }

    data class Global(val action: String) : ToolCall() {
        override val name: String = "global"
    }

    data class OpenApp(val target: String) : ToolCall() {
        override val name: String = "open_app"
    }

    data class LaunchApp(val target: String) : ToolCall() {
        override val name: String = "launch_app"
    }

    data class OpenUrl(val url: String) : ToolCall() {
        override val name: String = "open_url"
    }

    data class DownloadUrl(
        val url: String,
        val filename: String = "",
    ) : ToolCall() {
        override val name: String = "download_url"
    }

    data class ScrollTo(val text: String) : ToolCall() {
        override val name: String = "scroll_to"
    }

    data class WaitFor(
        val text: String,
        val timeoutMs: Int = 8000,
    ) : ToolCall() {
        override val name: String = "wait_for"
    }

    data class Wait(val ms: Int = 500) : ToolCall() {
        override val name: String = "wait"
    }

    data object Screenshot : ToolCall() {
        override val name: String = "screenshot"
    }

    data class AskUser(val question: String) : ToolCall() {
        override val name: String = "ask_user"
    }

    data class Done(val summary: String = "") : ToolCall() {
        override val name: String = "done"
    }

    data class Reply(val text: String) : ToolCall() {
        override val name: String = "reply"
    }

    data object Diagnostics : ToolCall() {
        override val name: String = "diagnostics"
    }
}

data class ParsedTurn(
    val assistantText: String,
    val calls: List<ToolCall>,
    val parseError: String? = null,
)
