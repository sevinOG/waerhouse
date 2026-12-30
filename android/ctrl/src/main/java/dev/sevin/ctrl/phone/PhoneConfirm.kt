package dev.sevin.ctrl.phone

import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

object PhoneConfirm {
    @Volatile
    private var latch: CountDownLatch? = null

    @Volatile
    private var accepted = false

    fun ask(): Boolean {
        val wait = CountDownLatch(1)
        latch = wait
        accepted = false
        wait.await(60, TimeUnit.SECONDS)
        latch = null
        return accepted
    }

    fun resolve(ok: Boolean) {
        accepted = ok
        latch?.countDown()
    }
}
