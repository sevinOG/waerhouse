package dev.sevin.ctrl.inference

import dev.sevin.ctrl.a11y.Bounds
import dev.sevin.ctrl.a11y.FeedSnapshot
import dev.sevin.ctrl.a11y.IndexedNode
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalFeedTest {
    @Test
    fun keepsClickableNodesAndTruncatesText() {
        val long = "x".repeat(120)
        val feed = FeedSnapshot(
            packageName = "com.example",
            json = "{}",
            nodes = listOf(
                node(1, text = long, clickable = true),
                node(2, text = "hidden label", clickable = false),
                node(3, text = "Search", editable = true),
            ),
            meaningfulCount = 3,
            truncated = false,
        )
        val trimmed = LocalFeed.trim(feed, topN = 2, textMax = 16)
        assertTrue(trimmed.contains("#1"))
        assertTrue(trimmed.contains("#3"))
        assertFalse(trimmed.contains("#2"))
        assertTrue(trimmed.contains("…"))
        assertFalse(trimmed.contains(long))
    }

    private fun node(
        index: Int,
        text: String,
        clickable: Boolean = false,
        editable: Boolean = false,
    ) = IndexedNode(
        index = index,
        className = "TextView",
        text = text,
        contentDescription = null,
        viewId = null,
        bounds = Bounds(0, 0, 10, 10),
        clickable = clickable,
        editable = editable,
        scrollable = false,
        checked = null,
        focused = false,
        password = false,
    )
}
