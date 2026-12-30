package dev.sevin.ctrl.safety

import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream

data class AgentRunState(
    val running: Boolean,
    val command: String,
    val startedAt: Long,
)

/**
 * Durable agent run flag. A leftover running=true after process death means
 * the last run was interrupted and must not be auto-resumed.
 */
class AgentRunStore(private val file: File) {
    @Synchronized
    fun read(): AgentRunState {
        if (!file.exists()) return IDLE
        return try {
            val obj = JSONObject(file.readText())
            AgentRunState(
                running = obj.optBoolean("running", false),
                command = obj.optString("command"),
                startedAt = obj.optLong("startedAt", 0L),
            )
        } catch (_: Exception) {
            IDLE
        }
    }

    @Synchronized
    fun markRunning(command: String) {
        write(AgentRunState(true, ChatHistoryStore.sanitize(command).take(500), System.currentTimeMillis()))
    }

    @Synchronized
    fun markIdle() {
        write(IDLE)
    }

    fun wasInterrupted(): Boolean = read().running

    private fun write(state: AgentRunState) {
        file.parentFile?.mkdirs()
        val body = JSONObject()
            .put("running", state.running)
            .put("command", state.command)
            .put("startedAt", state.startedAt)
            .toString()
        FileOutputStream(file).use { out ->
            out.write(body.toByteArray(Charsets.UTF_8))
            out.fd.sync()
        }
    }

    companion object {
        val IDLE = AgentRunState(false, "", 0L)
    }
}
