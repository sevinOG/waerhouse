package dev.sevin.ctrl.capture

object ScreenshotCapture {
    const val WINDOW_CAPTURE_SDK = 34
    const val A11Y_TIMEOUT_MS = 3000L

    fun useWindowCapture(sdkInt: Int, windowId: Int?): Boolean =
        sdkInt >= WINDOW_CAPTURE_SDK && windowId != null && windowId >= 0

    fun hideOverlayFallback(sdkInt: Int, windowCaptureOk: Boolean): Boolean =
        !windowCaptureOk || sdkInt < WINDOW_CAPTURE_SDK
}
