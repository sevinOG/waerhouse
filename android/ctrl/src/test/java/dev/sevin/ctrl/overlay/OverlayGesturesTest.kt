package dev.sevin.ctrl.overlay

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayGesturesTest {
    @Test
    fun snapsToNearestSideEdge() {
        assertEquals(6, OverlayGestures.nearestSideX(40, 46, 1080, 6))
        assertEquals(1080 - 46 - 6, OverlayGestures.nearestSideX(900, 46, 1080, 6))
    }

    @Test
    fun magnetPullsTowardCloseTarget() {
        val pulled = OverlayGestures.magnetize(100f, 100f, 120f, 110f, 80f)
        assertTrue(pulled.first > 100f)
        assertTrue(pulled.second > 100f)
        val far = OverlayGestures.magnetize(0f, 0f, 400f, 400f, 40f)
        assertEquals(0f, far.first)
        assertEquals(0f, far.second)
    }

    @Test
    fun flingOffEdgeDismisses() {
        assertTrue(OverlayGestures.flungOffEdge(10, 46, 1080, -2200f))
        assertTrue(OverlayGestures.flungOffEdge(1000, 46, 1080, 2200f))
        assertFalse(OverlayGestures.flungOffEdge(400, 46, 1080, 400f))
        assertTrue(OverlayGestures.inRadius(10f, 10f, 12f, 11f, 8f))
    }
}
