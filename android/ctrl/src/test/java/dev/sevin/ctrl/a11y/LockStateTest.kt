package dev.sevin.ctrl.a11y

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LockStateTest {
    @Test
    fun lockedOnlyWhenKeyguardReportsLocked() {
        assertTrue(LockState.isLocked(true))
        assertFalse(LockState.isLocked(false))
        assertEquals(1, LockState.feedFlag(true))
        assertEquals(0, LockState.feedFlag(false))
        assertEquals("unlocked", LockState.describe(false))
    }

    @Test
    fun systemUiFeedDoesNotImplyLocked() {
        val feed = NodeTreeSerializer.serialize(
            RawNode(
                className = "android.widget.TextView",
                text = "12:00",
                contentDescription = "Battery 80 percent",
                bounds = Bounds(0, 0, 80, 40),
            ),
            "com.android.systemui",
            locked = LockState.isLocked(false),
        )
        assertFalse(feed.locked)
        assertTrue(feed.json.contains("\"locked\":0"))
        assertFalse(LockState.isLocked(false))
    }
}
