package dev.sevin.ctrl.a11y

/**
 * Picks the window CTRL should read. Pure Kotlin so unit tests can cover
 * the CTRL-foreground / SystemUI-only case without the Android framework.
 */
data class WindowSummary(
    val type: Int,
    val packageName: String,
    val focused: Boolean = false,
    val active: Boolean = false,
    val layer: Int = 0,
    val title: String = "",
    val id: Int = -1,
)

data class WindowChoice(
    val packageName: String,
    val appIndex: Int?,
    val extraIndices: List<Int>,
    val usedLauncherFallback: Boolean,
    val windowListLog: String,
    val reason: String,
)

object WindowSelector {
    const val TYPE_APPLICATION = 1
    const val TYPE_INPUT_METHOD = 2
    const val TYPE_SYSTEM = 3
    const val UNKNOWN_PACKAGE = "unknown"

    private val LAUNCHER_HINTS = listOf(
        "launcher",
        "com.android.launcher",
        "com.google.android.apps.nexuslauncher",
        "com.sec.android.app.launcher",
        "com.miui.home",
        "com.huawei.android.launcher",
        "com.oppo.launcher",
        "com.oneplus.launcher",
        "com.nothing.launcher",
    )

    fun isCtrl(packageName: String): Boolean =
        packageName == TargetResolver.CTRL_PACKAGE

    fun isSystemUi(packageName: String): Boolean {
        val pkg = packageName.lowercase()
        return pkg == "com.android.systemui" || pkg.endsWith(".systemui")
    }

    fun isLauncher(packageName: String, launchers: Set<String> = emptySet()): Boolean {
        if (packageName.isBlank()) return false
        if (packageName in launchers) return true
        val pkg = packageName.lowercase()
        return LAUNCHER_HINTS.any { pkg == it || pkg.contains("launcher") }
    }

    fun formatWindowList(windows: List<WindowSummary>): String {
        if (windows.isEmpty()) return "(no windows)"
        return windows.mapIndexed { index, window ->
            val pkg = window.packageName.ifBlank { "?" }
            "#$index type=${typeName(window.type)} pkg=$pkg layer=${window.layer}" +
                (if (window.focused) " focused" else "") +
                (if (window.active) " active" else "") +
                (if (window.title.isNotBlank()) " title=${window.title}" else "")
        }.joinToString("; ")
    }

    fun select(
        windows: List<WindowSummary>,
        launchers: Set<String> = emptySet(),
        ctrlPackage: String = TargetResolver.CTRL_PACKAGE,
    ): WindowChoice {
        val log = formatWindowList(windows)
        val extras = windows.mapIndexedNotNull { index, window ->
            val extraType = window.type == TYPE_INPUT_METHOD || window.type == TYPE_SYSTEM
            if (extraType && window.packageName != ctrlPackage) index else null
        }

        val apps = windows.mapIndexedNotNull { index, window ->
            if (window.type != TYPE_APPLICATION) return@mapIndexedNotNull null
            if (window.packageName == ctrlPackage) return@mapIndexedNotNull null
            if (isSystemUi(window.packageName)) return@mapIndexedNotNull null
            index to window
        }

        val topApp = apps
            .filter { !isLauncher(it.second.packageName, launchers) }
            .maxWithOrNull(windowOrder())
        if (topApp != null) {
            val otherApps = apps.map { it.first }.filter { it != topApp.first }
            return WindowChoice(
                packageName = resolvedPackage(topApp.second.packageName, windows),
                appIndex = topApp.first,
                extraIndices = extras + otherApps,
                usedLauncherFallback = false,
                windowListLog = log,
                reason = "top application window",
            )
        }

        val launcher = apps
            .filter { isLauncher(it.second.packageName, launchers) }
            .maxWithOrNull(windowOrder())
            ?: windows.mapIndexedNotNull { index, window ->
                if (window.packageName == ctrlPackage) return@mapIndexedNotNull null
                if (!isLauncher(window.packageName, launchers)) return@mapIndexedNotNull null
                index to window
            }.maxWithOrNull(windowOrder())
        if (launcher != null) {
            return WindowChoice(
                packageName = resolvedPackage(launcher.second.packageName, windows),
                appIndex = launcher.first,
                extraIndices = extras,
                usedLauncherFallback = true,
                windowListLog = log,
                reason = "launcher fallback",
            )
        }

        return WindowChoice(
            packageName = resolvedPackage("", windows),
            appIndex = null,
            extraIndices = extras,
            usedLauncherFallback = false,
            windowListLog = log,
            reason = "no non-CTRL application window",
        )
    }

    fun hasUsableAppWindow(
        windows: List<WindowSummary>,
        launchers: Set<String> = emptySet(),
    ): Boolean {
        val choice = select(windows, launchers)
        val pkg = choice.packageName
        return choice.appIndex != null &&
            pkg.isNotBlank() &&
            pkg != UNKNOWN_PACKAGE &&
            pkg != TargetResolver.CTRL_PACKAGE &&
            !isSystemUi(pkg)
    }

    private fun resolvedPackage(preferred: String, windows: List<WindowSummary>): String {
        if (preferred.isNotBlank() && preferred != TargetResolver.CTRL_PACKAGE) return preferred
        val fallback = windows
            .map { it.packageName }
            .firstOrNull {
                it.isNotBlank() &&
                    it != TargetResolver.CTRL_PACKAGE &&
                    !isSystemUi(it)
            }
        return fallback ?: UNKNOWN_PACKAGE
    }

    private fun windowOrder(): Comparator<Pair<Int, WindowSummary>> =
        compareBy<Pair<Int, WindowSummary>> { it.second.focused }
            .thenBy { it.second.active }
            .thenBy { it.second.layer }

    private fun typeName(type: Int): String = when (type) {
        TYPE_APPLICATION -> "app"
        TYPE_INPUT_METHOD -> "ime"
        TYPE_SYSTEM -> "system"
        else -> type.toString()
    }
}
