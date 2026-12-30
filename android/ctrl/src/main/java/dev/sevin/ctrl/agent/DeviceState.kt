package dev.sevin.ctrl.agent

data class DeviceState(
    val keyguardLocked: Boolean,
    val isInteractive: Boolean,
    val foregroundPackage: String,
) {
    fun render(): String = buildString {
        append("device_state:\n")
        append("keyguardLocked=").append(keyguardLocked).append('\n')
        append("isInteractive=").append(isInteractive).append('\n')
        append("foregroundPackage=").append(foregroundPackage.ifBlank { "unknown" }).append('\n')
        append("Only keyguardLocked=true means the phone is locked. ")
        append("SystemUI, status bar, or notification shade nodes do not mean locked.")
    }

    val locked: Boolean get() = keyguardLocked
}
