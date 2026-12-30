package dev.sevin.ctrl.agent

import dev.sevin.ctrl.a11y.FeedSnapshot

object ConfirmDialog {
    private val LABELS = listOf(
        "download", "confirm", "allow", "approve", "open", "save", "keep",
        "continue", "ok", "yes", "install",
    )

    fun present(feed: FeedSnapshot): Boolean {
        return feed.nodes.any { node ->
            val label = listOfNotNull(node.text, node.contentDescription, node.hint)
                .joinToString(" ")
                .lowercase()
            node.clickable && LABELS.any { label.contains(it) }
        }
    }
}
