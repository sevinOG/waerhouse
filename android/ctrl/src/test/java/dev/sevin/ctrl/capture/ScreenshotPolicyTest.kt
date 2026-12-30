package dev.sevin.ctrl.capture

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ScreenshotPolicyTest {
    @Test
    fun prefersAccessibilityScreenshotOnApi30() {
        assertEquals(
            ScreenshotStep.USE_A11Y,
            ScreenshotPolicy.firstStep(sdkInt = 34, a11yConnected = true, screenshotsEnabled = true),
        )
        assertEquals(
            ScreenshotStep.USE_PROJECTION,
            ScreenshotPolicy.firstStep(sdkInt = 28, a11yConnected = true, screenshotsEnabled = true),
        )
    }

    @Test
    fun fallsBackToProjectionThenConsentPrompt() {
        assertEquals(ScreenshotStep.USE_PROJECTION, ScreenshotPolicy.afterA11yMiss(projectionReady = true))
        assertEquals(ScreenshotStep.PROMPT_CONSENT, ScreenshotPolicy.afterA11yMiss(projectionReady = false))
        assertEquals(ScreenshotStep.PROMPT_CONSENT, ScreenshotPolicy.afterProjectionMiss())
    }

    @Test
    fun windowCaptureIsPreferredOnApi34() {
        assertTrue(ScreenshotCapture.useWindowCapture(34, 3))
        assertFalse(ScreenshotCapture.useWindowCapture(30, 3))
        assertTrue(ScreenshotCapture.hideOverlayFallback(30, windowCaptureOk = false))
    }
}
