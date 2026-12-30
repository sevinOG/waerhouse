package dev.sevin.ctrl.power

import android.content.Context
import android.os.Handler
import android.os.Looper
import android.os.PowerManager
import android.util.Log

class RunWakeLock(context: Context) {
    private val app = context.applicationContext
    private val pm = app.getSystemService(Context.POWER_SERVICE) as PowerManager
    private val handler = Handler(Looper.getMainLooper())
    private var partial: PowerManager.WakeLock? = null
    private var screen: PowerManager.WakeLock? = null
    private val timeoutRelease = Runnable {
        release("timeout")
        onTimeout?.invoke()
    }

    @Volatile
    var onTimeout: (() -> Unit)? = null

    @Volatile
    var held: Boolean = false
        private set

    @Synchronized
    fun acquire(keepScreenOn: Boolean, timeoutMs: Long = DEFAULT_TIMEOUT_MS) {
        release("reacquire")
        try {
            partial = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "ctrl:run-partial").apply {
                setReferenceCounted(false)
                acquire(timeoutMs)
            }
            if (keepScreenOn) {
                @Suppress("DEPRECATION")
                screen = pm.newWakeLock(
                    PowerManager.SCREEN_BRIGHT_WAKE_LOCK or PowerManager.ACQUIRE_CAUSES_WAKEUP,
                    "ctrl:run-screen",
                ).apply {
                    setReferenceCounted(false)
                    acquire(timeoutMs)
                }
            }
            held = true
            handler.removeCallbacks(timeoutRelease)
            handler.postDelayed(timeoutRelease, timeoutMs)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to acquire run wake lock", e)
            release("acquire-failed")
        }
    }

    @Synchronized
    fun release(reason: String = "done") {
        handler.removeCallbacks(timeoutRelease)
        releaseLock(screen)
        releaseLock(partial)
        screen = null
        partial = null
        held = false
        if (reason != "reacquire") {
            Log.i(TAG, "Released run wake lock ($reason)")
        }
    }

    private fun releaseLock(lock: PowerManager.WakeLock?) {
        try {
            if (lock?.isHeld == true) lock.release()
        } catch (_: Exception) {
        }
    }

    companion object {
        const val DEFAULT_TIMEOUT_MS = 20 * 60 * 1000L
        private const val TAG = "RunWakeLock"
    }
}
