package dev.sevin.ctrl.capture

/**
 * Screenshot order: AccessibilityService.takeScreenshot first, then an
 * already-granted MediaProjection, then a consent prompt.
 */
enum class ScreenshotStep {
    USE_A11Y,
    USE_PROJECTION,
    PROMPT_CONSENT,
}

object ScreenshotPolicy {
    const val A11Y_SCREENSHOT_SDK = 30

    fun firstStep(sdkInt: Int, a11yConnected: Boolean, screenshotsEnabled: Boolean): ScreenshotStep {
        if (!screenshotsEnabled) return ScreenshotStep.PROMPT_CONSENT
        if (sdkInt >= A11Y_SCREENSHOT_SDK && a11yConnected) return ScreenshotStep.USE_A11Y
        return ScreenshotStep.USE_PROJECTION
    }

    fun afterA11yMiss(projectionReady: Boolean): ScreenshotStep =
        if (projectionReady) ScreenshotStep.USE_PROJECTION else ScreenshotStep.PROMPT_CONSENT

    fun afterProjectionMiss(): ScreenshotStep = ScreenshotStep.PROMPT_CONSENT
}
