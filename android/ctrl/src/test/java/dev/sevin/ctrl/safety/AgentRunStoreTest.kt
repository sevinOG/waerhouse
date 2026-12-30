package dev.sevin.ctrl.safety

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class AgentRunStoreTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun leftoverRunningFlagMeansInterruptedAndIsNotResumed() {
        val file = tmp.newFile("agent_run.json")
        val store = AgentRunStore(file)
        store.markRunning("visually use Discord")
        assertTrue(store.wasInterrupted())
        assertEquals("visually use Discord", store.read().command)

        // Launch path: detect interruption, then mark idle. Never auto-resume.
        val interrupted = store.wasInterrupted()
        store.markIdle()
        assertTrue(interrupted)
        assertFalse(store.wasInterrupted())
        assertFalse(store.read().running)
    }
}
