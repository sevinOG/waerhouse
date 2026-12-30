package dev.sevin.ctrl.phone

import dev.sevin.ctrl.CtrlApp
import java.util.concurrent.atomic.AtomicBoolean

/** Polls the PC for phone tools while the APK is paired. One job at a time. */
object PhoneToolPoller {
    private val started = AtomicBoolean(false)

    @Volatile
    private var stopRequested = false

    private var quietTicks = 0

    fun start() {
        if (!started.compareAndSet(false, true)) return
        Thread({
            while (started.get()) {
                try {
                    tick()
                } catch (_: Exception) {
                }
                Thread.sleep(450)
            }
        }, "phone-tool-poller").apply { isDaemon = true }.start()
    }

    fun requestStop() {
        stopRequested = true
        PhoneApi.stopPhone()
        val chat = PhoneRunGate.chatId
        if (chat.isNotBlank()) PhoneApi.stopChat(chat)
        PhoneRunGate.finish("")
        CtrlApp.instance.runtime.progress = "Stopped"
        CtrlApp.instance.runtime.notifyChanged()
    }

    private fun tick() {
        val job = PhoneApi.claimJob()
        if (job == null) {
            settleIdleRun()
            return
        }
        quietTicks = 0
        val agent = job.optString("agent_id")
        val room = job.optString("room_id")
        if (PhoneRunGate.running && PhoneRunGate.agentId != agent && agent.isNotBlank()) {
            CtrlApp.instance.runtime.overlay.showConfirm("Another agent is controlling the phone. Stop that run?")
            val ok = PhoneConfirm.ask()
            CtrlApp.instance.runtime.overlay.hideConfirm()
            if (!ok) {
                PhoneApi.finishJob(job.optString("id"), "Another phone-control run is active.")
                return
            }
            requestStop()
        }
        stopRequested = false
        PhoneRunGate.begin(agent.ifBlank { "phone" }, room)
        PhoneToolRunner.resetSteps()
        PhoneRunGate.progress = job.optString("name")
        CtrlApp.instance.runtime.progress = PhoneRunGate.progress
        CtrlApp.instance.runtime.overlay.noteRun(PhoneRunGate.agentId)
        val result = if (stopRequested) "stopped: user" else PhoneToolRunner.run(job)
        PhoneApi.finishJob(job.optString("id"), result)
        // The room may call more tools. Leave the run marked until Stop or a quiet gap.
        CtrlApp.instance.runtime.notifyChanged()
    }

    /** Drop the progress ring once the agent is idle and no phone job arrives. */
    private fun settleIdleRun() {
        if (!PhoneRunGate.running) {
            quietTicks = 0
            return
        }
        quietTicks += 1
        if (quietTicks < 8) return
        val status = ChatHeadCatalog.status(PhoneRunGate.agentId)
        if (status == "thinking") return
        PhoneRunGate.finish("")
        quietTicks = 0
        CtrlApp.instance.runtime.overlay.noteRun("")
    }
}
