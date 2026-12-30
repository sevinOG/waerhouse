package dev.sevin.ctrl.a11y

/**
 * Lock state comes only from KeyguardManager. Status-bar / SystemUI nodes
 * are never treated as evidence that the phone is locked.
 */
object LockState {
    fun isLocked(keyguardLocked: Boolean): Boolean = keyguardLocked

    fun feedFlag(keyguardLocked: Boolean): Int = if (isLocked(keyguardLocked)) 1 else 0

    fun describe(keyguardLocked: Boolean): String =
        if (isLocked(keyguardLocked)) "locked" else "unlocked"
}
