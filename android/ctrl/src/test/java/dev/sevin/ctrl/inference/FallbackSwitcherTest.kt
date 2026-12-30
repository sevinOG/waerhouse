package dev.sevin.ctrl.inference

import dev.sevin.ctrl.provider.ProviderId
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FallbackSwitcherTest {
    @Test
    fun autoUsesServerWhenReachable() {
        val decision = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.AUTO, true, true)
        assertEquals(ProviderId.WAERHOUSE, decision.provider)
        assertFalse(decision.usingLocal)
    }

    @Test
    fun autoFallsBackWhenServerIsDownAndModelIsReady() {
        val decision = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.AUTO, false, true)
        assertEquals(ProviderId.LOCAL, decision.provider)
        assertTrue(decision.usingLocal)
    }

    @Test
    fun autoStaysOnServerWhenNoLocalModel() {
        val decision = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.AUTO, false, false)
        assertEquals(ProviderId.WAERHOUSE, decision.provider)
        assertFalse(decision.usingLocal)
    }

    @Test
    fun neverDoesNotFallBack() {
        val decision = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.NEVER, false, true)
        assertEquals(ProviderId.WAERHOUSE, decision.provider)
        assertFalse(decision.usingLocal)
    }

    @Test
    fun alwaysLocalIgnoresServer() {
        val decision = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.ALWAYS_LOCAL, true, true)
        assertEquals(ProviderId.LOCAL, decision.provider)
        assertTrue(decision.usingLocal)
    }

    @Test
    fun cloudProviderIsUnchanged() {
        val decision = FallbackSwitcher.decide(ProviderId.XAI, FallbackMode.AUTO, false, true)
        assertEquals(ProviderId.XAI, decision.provider)
        assertFalse(decision.usingLocal)
    }

    @Test
    fun serverReturnSwitchesBack() {
        val down = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.AUTO, false, true)
        val up = FallbackSwitcher.decide(ProviderId.WAERHOUSE, FallbackMode.AUTO, true, true)
        assertTrue(down.usingLocal)
        assertFalse(up.usingLocal)
        assertEquals(ProviderId.WAERHOUSE, up.provider)
    }

    @Test
    fun localRunRechecksServerOnAnInterval() {
        assertTrue(FallbackProbe.shouldProbe(usingLocal = false, msSinceLastProbe = 0))
        assertFalse(FallbackProbe.shouldProbe(usingLocal = true, msSinceLastProbe = 1_000))
        assertTrue(FallbackProbe.shouldProbe(usingLocal = true, msSinceLastProbe = FallbackProbe.LOCAL_RECHECK_MS))
    }
}
