package dev.sevin.ctrl.agent

data class DiagnosticsReport(
    val versionName: String,
    val feedPackage: String,
    val feedNodes: Int,
    val feedMeaningful: Int,
    val feedSparse: Boolean,
    val locked: Boolean,
    val windowList: String,
    val accessibilityOn: Boolean,
    val overlayGranted: Boolean,
    val overlayShowing: Boolean,
    val notificationsGranted: Boolean,
    val screenshotsEnabled: Boolean,
    val a11yScreenshotAvailable: Boolean,
    val mediaProjectionReady: Boolean,
    val lastErrors: String,
    val lastActionResult: String,
    val progress: String,
    val localEngine: String = "",
) {
    fun render(): String = buildString {
        append("CTRL diagnostics ").append(versionName).append('\n')
        append("feed: pkg=").append(feedPackage.ifBlank { "unknown" })
        append(" nodes=").append(feedNodes)
        append(" meaningful=").append(feedMeaningful)
        append(" sparse=").append(feedSparse).append('\n')
        append("lock: ").append(if (locked) "locked" else "unlocked")
        append(" (KeyguardManager only)\n")
        append("windows: ").append(windowList.ifBlank { "(none)" }).append('\n')
        append("permissions: a11y=").append(onOff(accessibilityOn))
        append(" overlay=").append(onOff(overlayGranted))
        append(" overlayShowing=").append(onOff(overlayShowing))
        append(" notifications=").append(onOff(notificationsGranted))
        append('\n')
        append("screenshots: enabled=").append(screenshotsEnabled)
        append(" a11yTakeScreenshot=").append(a11yScreenshotAvailable)
        append(" mediaProjection=").append(if (mediaProjectionReady) "ready" else "not granted")
        append('\n')
        append("progress: ").append(progress.ifBlank { "Idle" }).append('\n')
        if (localEngine.isNotBlank()) append("local: ").append(localEngine).append('\n')
        if (lastActionResult.isNotBlank()) {
            append("last action: ").append(lastActionResult).append('\n')
        }
        append("last errors:\n").append(lastErrors.ifBlank { "(none)" })
    }

    private fun onOff(value: Boolean): String = if (value) "on" else "off"
}
