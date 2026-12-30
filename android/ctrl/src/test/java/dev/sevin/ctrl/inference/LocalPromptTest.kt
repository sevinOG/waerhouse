package dev.sevin.ctrl.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class LocalPromptTest {
    @Test
    fun systemAndRequestStayIdenticalWhenOnlyTheFeedChanges() {
        val first = LocalPrompt.messages("Open Settings", "pkg=a", "#1 tap \"Wi-Fi\"", "")
        val second = LocalPrompt.messages("Open Settings", "pkg=b", "#2 tap \"Bluetooth\"", LocalPrompt.OWN_APP_NOTE)
        assertEquals(first[0], second[0])
        assertEquals(first[1], second[1])
        assertEquals("system", first[0].role)
        assertTrue(first[0].content.startsWith("You control an Android phone."))
        assertTrue(first[1].content.startsWith("REQUEST:"))
        assertTrue(second[2].content.contains("Bluetooth"))
        assertTrue(second[2].content.contains("launch_app"))
        assertTrue(first[2].content != second[2].content)
    }

    @Test
    fun cpuMigrationOverridesAnEarlierBackendOnce() {
        assertEquals("cpu", BackendMigration.migratedBackend(false, "vulkan"))
        assertEquals("cpu", BackendMigration.migratedBackend(false, "auto"))
        assertEquals("vulkan", BackendMigration.migratedBackend(true, "vulkan"))
        assertEquals("cpu", BackendMigration.migratedBackend(true, null))
    }
}
