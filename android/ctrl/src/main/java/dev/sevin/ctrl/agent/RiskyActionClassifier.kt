package dev.sevin.ctrl.agent

import dev.sevin.ctrl.a11y.IndexedNode

enum class RiskKind {
    NONE,
    SEND,
    PAY,
    DELETE,
    UNINSTALL,
    PERMISSION,
    PASSWORD,
    DOWNLOAD,
}

data class RiskDecision(
    val kind: RiskKind,
    val requiresConfirm: Boolean,
    val blocked: Boolean,
    val reason: String,
)

/**
 * Classifies tool calls that need an explicit user confirm, and blocks password typing.
 */
object RiskyActionClassifier {
    private val SEND = listOf("send", "submit", "post", "reply", "share")
    private val PAY = listOf("pay", "buy", "purchase", "checkout", "place order", "order now", "confirm payment")
    private val DELETE = listOf("delete", "remove", "trash", "erase", "clear all")
    private val UNINSTALL = listOf("uninstall")
    private val PERMISSION = listOf(
        "allow", "grant", "permission", "while using", "only this time",
        "don't allow", "deny", "app settings", "install unknown",
    )

    fun classify(call: ToolCall, target: IndexedNode?, downloadBytes: Long = -1L): RiskDecision {
        if (call is ToolCall.TypeText && target?.password == true) {
            return RiskDecision(
                kind = RiskKind.PASSWORD,
                requiresConfirm = false,
                blocked = true,
                reason = "Refusing to type into a password field",
            )
        }

        val haystack = buildString {
            append(call.name).append(' ')
            when (call) {
                is ToolCall.Tap -> append(targetLabel(target))
                is ToolCall.TypeText -> append(call.text).append(' ').append(targetLabel(target))
                is ToolCall.OpenApp -> append(call.target)
                is ToolCall.LaunchApp -> append(call.target)
                is ToolCall.OpenUrl -> append(call.url)
                is ToolCall.DownloadUrl -> append(call.url).append(' ').append(call.filename)
                is ToolCall.ScrollTo -> append(call.text)
                is ToolCall.WaitFor -> append(call.text)
                is ToolCall.Global -> append(call.action)
                is ToolCall.AskUser -> append(call.question)
                is ToolCall.Done -> append(call.summary)
                else -> {}
            }
        }.lowercase()

        if (call is ToolCall.DownloadUrl && downloadBytes > 2L * 1024L * 1024L * 1024L) {
            return confirm(RiskKind.DOWNLOAD, "Download is larger than 2 GB")
        }
        if ((call is ToolCall.OpenApp && looksLikeSettings(call.target)) ||
            (call is ToolCall.LaunchApp && looksLikeSettings(call.target))
        ) {
            return confirm(RiskKind.PERMISSION, "Opening settings or permission UI")
        }
        if (call is ToolCall.Global && call.action.lowercase() in setOf("quick_settings", "notifications")) {
            // Opening the shade is not itself a permission change.
        }

        return when {
            containsAny(haystack, UNINSTALL) -> confirm(RiskKind.UNINSTALL, "Looks like an uninstall")
            containsAny(haystack, PAY) -> confirm(RiskKind.PAY, "Looks like a payment or checkout")
            containsAny(haystack, DELETE) -> confirm(RiskKind.DELETE, "Looks like a delete")
            containsAny(haystack, SEND) && call is ToolCall.Tap -> confirm(RiskKind.SEND, "Looks like a send")
            containsAny(haystack, PERMISSION) && (call is ToolCall.Tap || call is ToolCall.OpenApp) ->
                confirm(RiskKind.PERMISSION, "Looks like a permission or settings change")
            else -> RiskDecision(RiskKind.NONE, requiresConfirm = false, blocked = false, reason = "")
        }
    }

    private fun confirm(kind: RiskKind, reason: String) =
        RiskDecision(kind, requiresConfirm = true, blocked = false, reason = reason)

    private fun targetLabel(target: IndexedNode?): String {
        if (target == null) return ""
        return listOfNotNull(target.text, target.contentDescription, target.viewId).joinToString(" ")
    }

    private fun containsAny(haystack: String, needles: List<String>): Boolean =
        needles.any { haystack.contains(it) }

    private fun looksLikeSettings(target: String): Boolean {
        val t = target.lowercase()
        return t.contains("settings") || t.contains("permission") ||
            t == "com.android.settings" || t.contains("packageinstaller")
    }
}
