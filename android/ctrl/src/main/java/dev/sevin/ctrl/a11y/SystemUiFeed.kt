package dev.sevin.ctrl.a11y

object SystemUiFeed {
    fun looksLikeSystemUiOnly(feed: FeedSnapshot): Boolean {
        if (WindowSelector.isSystemUi(feed.packageName)) return true
        if (feed.packageName == WindowSelector.UNKNOWN_PACKAGE && feed.nodes.isNotEmpty()) {
            val labels = feed.nodes.mapNotNull { node ->
                listOfNotNull(node.text, node.contentDescription, node.viewId).joinToString(" ").ifBlank { null }
            }
            if (labels.isEmpty()) return feed.meaningfulCount <= 8
            val systemish = labels.count { label ->
                val value = label.lowercase()
                value.contains("battery") || value.contains("wifi") || value.contains("vpn") ||
                    value.contains("notification") || value.contains("clock") ||
                    value.matches(Regex(".*\\d{1,2}:\\d{2}.*"))
            }
            return systemish >= (labels.size / 2).coerceAtLeast(1) && feed.nodes.size <= 16
        }
        return false
    }
}
