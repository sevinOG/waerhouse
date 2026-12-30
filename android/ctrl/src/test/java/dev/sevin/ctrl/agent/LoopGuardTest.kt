package dev.sevin.ctrl.agent

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class LoopGuardTest {
    @Test
    fun stopsWhenSameFailedCallRepeats() {
        val guard = LoopGuard()
        val call = ToolCall.TypeText("grok was here", index = 4)
        val signature = LoopGuard.signature(call)
        assertFalse(guard.observe(signature, "set_text ignored by app", "screen-a"))
        assertTrue(guard.observe(signature, "set_text ignored by app", "screen-a"))
    }

    @Test
    fun stopsWhenSameCallLeavesScreenUnchanged() {
        val guard = LoopGuard()
        val signature = LoopGuard.signature(ToolCall.Tap(index = 2))
        assertFalse(guard.observe(signature, "ok", "same-feed"))
        assertTrue(guard.observe(signature, "ok", "same-feed"))
    }

    @Test
    fun differentCallResetsTheGuard() {
        val guard = LoopGuard()
        assertFalse(guard.observe("type:1:hi", "type failed", "a"))
        assertFalse(guard.observe("tap:2", "tap failed", "a"))
        assertTrue(guard.observe("tap:2", "tap failed", "a"))
    }

    @Test
    fun screenshotsDoNotCountAsRepeats() {
        val guard = LoopGuard()
        assertFalse(guard.observe("screenshot", "screenshot captured", "same"))
        assertFalse(guard.observe("screenshot", "screenshot captured", "same"))
        assertFalse(guard.observe("screenshot", "screenshot captured", "same"))
    }
}
