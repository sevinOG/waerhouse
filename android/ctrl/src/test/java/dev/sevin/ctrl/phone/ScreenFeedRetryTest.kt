package dev.sevin.ctrl.phone

import dev.sevin.ctrl.a11y.FeedSnapshot
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenFeedRetryTest {
    @Test
    fun unknownEmptyFeedIsNotUsable() {
        val feed = FeedSnapshot("unknown", """{"pkg":"unknown","locked":0,"n":0,"nodes":[]}""", emptyList(), 0, false)
        assertFalse(ScreenFeedRetry.usable(feed))
        assertTrue(ScreenFeedRetry.note(feed).contains("Do not launch the app again"))
    }

    @Test
    fun namedPackageWithNoNodesIsNotUsable() {
        val feed = FeedSnapshot("com.discord", """{"pkg":"com.discord","locked":0,"n":0,"nodes":[]}""", emptyList(), 0, false)
        assertFalse(ScreenFeedRetry.usable(feed))
    }
}
