package dev.sevin.ctrl.a11y

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class WindowSelectorTest {
    @Test
    fun skipsCtrlAndSystemUiWhenCtrlWasForeground() {
        val windows = listOf(
            WindowSummary(WindowSelector.TYPE_SYSTEM, "com.android.systemui", layer = 3),
            WindowSummary(WindowSelector.TYPE_APPLICATION, TargetResolver.CTRL_PACKAGE, focused = true, layer = 2),
            WindowSummary(WindowSelector.TYPE_APPLICATION, "com.sec.android.app.launcher", layer = 1),
        )
        val choice = WindowSelector.select(windows, setOf("com.sec.android.app.launcher"))
        assertEquals("com.sec.android.app.launcher", choice.packageName)
        assertTrue(choice.usedLauncherFallback)
        assertTrue(choice.packageName.isNotBlank())
        assertFalse(WindowSelector.hasUsableAppWindow(windows.take(2)))
    }

    @Test
    fun picksTopNonCtrlApplicationOverLauncher() {
        val windows = listOf(
            WindowSummary(WindowSelector.TYPE_APPLICATION, "com.sec.android.app.launcher", layer = 1),
            WindowSummary(WindowSelector.TYPE_APPLICATION, "com.discord", focused = true, layer = 4),
            WindowSummary(WindowSelector.TYPE_APPLICATION, TargetResolver.CTRL_PACKAGE, layer = 5),
            WindowSummary(WindowSelector.TYPE_SYSTEM, "com.android.systemui", layer = 6),
        )
        val choice = WindowSelector.select(windows, setOf("com.sec.android.app.launcher"))
        assertEquals("com.discord", choice.packageName)
        assertEquals(1, choice.appIndex)
        assertFalse(choice.usedLauncherFallback)
        assertTrue(WindowSelector.hasUsableAppWindow(windows, setOf("com.sec.android.app.launcher")))
        assertTrue(choice.extraIndices.contains(0))
    }

    @Test
    fun neverReportsBlankPackageAndLogsWindows() {
        val windows = listOf(
            WindowSummary(WindowSelector.TYPE_SYSTEM, "com.android.systemui", layer = 2),
            WindowSummary(WindowSelector.TYPE_APPLICATION, TargetResolver.CTRL_PACKAGE, focused = true, layer = 1),
        )
        val choice = WindowSelector.select(windows)
        assertEquals(WindowSelector.UNKNOWN_PACKAGE, choice.packageName)
        assertTrue(choice.packageName.isNotBlank())
        assertTrue(choice.windowListLog.contains("com.android.systemui"))
        assertTrue(choice.windowListLog.contains(TargetResolver.CTRL_PACKAGE))
        assertTrue(choice.reason.contains("no non-CTRL"))
    }
}
