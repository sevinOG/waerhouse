package dev.sevin.ctrl.agent

import org.junit.Assert.assertTrue
import org.junit.Test

class DiagnosticsTest {
    @Test
    fun rendersFeedWindowsPermissionsAndErrors() {
        val text = DiagnosticsReport(
            versionName = "0.1.4",
            feedPackage = "com.discord",
            feedNodes = 18,
            feedMeaningful = 12,
            feedSparse = false,
            locked = false,
            windowList = "#0 type=app pkg=com.discord focused",
            accessibilityOn = true,
            overlayGranted = true,
            overlayShowing = false,
            notificationsGranted = true,
            screenshotsEnabled = true,
            a11yScreenshotAvailable = true,
            mediaProjectionReady = false,
            lastErrors = "FEED_ERROR none",
            lastActionResult = "typed and verified",
            progress = "Idle",
        ).render()
        assertTrue(text.contains("pkg=com.discord"))
        assertTrue(text.contains("nodes=18"))
        assertTrue(text.contains("KeyguardManager only"))
        assertTrue(text.contains("com.discord"))
        assertTrue(text.contains("a11y=on"))
        assertTrue(text.contains("mediaProjection=not granted"))
        assertTrue(text.contains("FEED_ERROR none"))
        assertTrue(text.contains("typed and verified"))
    }
}
