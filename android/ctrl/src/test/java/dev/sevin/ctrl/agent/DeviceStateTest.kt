package dev.sevin.ctrl.agent

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceStateTest {
    @Test
    fun onlyKeyguardLockedMeansLocked() {
        val unlocked = DeviceState(keyguardLocked = false, isInteractive = true, foregroundPackage = "com.android.systemui")
        assertFalse(unlocked.locked)
        assertTrue(unlocked.render().contains("keyguardLocked=false"))
        assertTrue(unlocked.render().contains("do not mean locked"))

        val locked = DeviceState(keyguardLocked = true, isInteractive = false, foregroundPackage = "com.android.systemui")
        assertTrue(locked.locked)
        assertTrue(locked.render().contains("keyguardLocked=true"))
        assertTrue(locked.render().contains("isInteractive=false"))
    }
}
