package dev.sevin.ctrl.inference

import dev.sevin.ctrl.a11y.FeedSnapshot
import dev.sevin.ctrl.a11y.IndexedNode

/** Compact accessibility feed for the on-device model. */
object LocalFeed {
    const val TOP_N = 24
    const val TEXT_MAX = 72

    fun trim(feed: FeedSnapshot, topN: Int = TOP_N, textMax: Int = TEXT_MAX): String {
        val ranked = feed.nodes
            .filter { it.clickable || it.editable || it.scrollable || !label(it).isNullOrBlank() }
            .sortedWith(
                compareByDescending<IndexedNode> { it.editable }
                    .thenByDescending { it.clickable }
                    .thenByDescending { it.focused }
                    .thenBy { it.index },
            )
            .take(topN)
            .sortedBy { it.index }
        return buildString {
            append("pkg=").append(feed.packageName.ifBlank { "unknown" })
            append(" locked=").append(if (feed.locked) 1 else 0)
            append(" n=").append(ranked.size).append('\n')
            for (node in ranked) {
                append('#').append(node.index)
                if (node.clickable) append(" tap")
                if (node.editable) append(" edit")
                if (node.scrollable) append(" scroll")
                if (node.password) append(" password")
                val text = clip(label(node), textMax)
                if (!text.isNullOrBlank()) append(" \"").append(text).append('"')
                append('\n')
            }
        }.trimEnd()
    }

    private fun label(node: IndexedNode): String? {
        return node.text?.takeIf { it.isNotBlank() }
            ?: node.contentDescription?.takeIf { it.isNotBlank() }
            ?: node.hint?.takeIf { it.isNotBlank() }
    }

    private fun clip(value: String?, max: Int): String? {
        if (value == null) return null
        val flat = value.replace('\n', ' ').trim()
        if (flat.length <= max) return flat
        return flat.take(max - 1) + "…"
    }
}
