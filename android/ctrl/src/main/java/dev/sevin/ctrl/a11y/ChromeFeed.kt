package dev.sevin.ctrl.a11y

object ChromeFeed {
    fun isBrowser(packageName: String): Boolean {
        val pkg = packageName.lowercase()
        return pkg.contains("chrome") ||
            pkg.contains("browser") ||
            pkg.contains("firefox") ||
            pkg.contains("webview")
    }

    fun hasWebContent(feed: FeedSnapshot): Boolean =
        feed.nodes.any { it.className.contains("WebView", ignoreCase = true) } ||
            feed.nodes.any { !it.text.isNullOrBlank() || !it.contentDescription.isNullOrBlank() }

    fun needsRefresh(feed: FeedSnapshot, sparseThreshold: Int): Boolean {
        val browser = isBrowser(feed.packageName) ||
            feed.nodes.any { it.className.contains("WebView", ignoreCase = true) }
        if (!browser) return false
        return feed.isSparse(sparseThreshold) || feed.nodes.size < 8 || !hasWebContent(feed)
    }
}
