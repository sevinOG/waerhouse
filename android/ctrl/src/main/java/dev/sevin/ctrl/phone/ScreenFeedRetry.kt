package dev.sevin.ctrl.phone

import dev.sevin.ctrl.a11y.FeedSnapshot
import dev.sevin.ctrl.a11y.WindowSelector

/** Decides whether a phone screen read is usable, or should be retried. */
object ScreenFeedRetry {
    const val ATTEMPTS = 20
    const val PAUSE_MS = 200L

    fun usable(feed: FeedSnapshot): Boolean {
        val pkg = feed.packageName.trim()
        if (pkg.isEmpty() || pkg == WindowSelector.UNKNOWN_PACKAGE) return false
        return feed.nodes.isNotEmpty()
    }

    fun note(feed: FeedSnapshot): String {
        if (usable(feed)) return ""
        val pkg = feed.packageName.ifBlank { WindowSelector.UNKNOWN_PACKAGE }
        return "screen still empty (pkg=$pkg, n=${feed.nodes.size}). Call phone_screen again. Do not launch the app again."
    }
}
