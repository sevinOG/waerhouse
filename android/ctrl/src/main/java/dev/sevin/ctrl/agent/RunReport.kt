package dev.sevin.ctrl.agent

class RunReport {
    var stepsUsed: Int = 0
        private set
    var retries: Int = 0
        private set
    private val failures = mutableListOf<String>()
    private val slowActions = mutableListOf<String>()
    private val recoveries = mutableListOf<String>()
    private val notes = mutableListOf<String>()

    fun reset() {
        stepsUsed = 0
        retries = 0
        failures.clear()
        slowActions.clear()
        recoveries.clear()
        notes.clear()
    }

    fun countStep() {
        stepsUsed++
    }

    fun retry(reason: String) {
        retries++
        notes += "retry: $reason"
    }

    fun failure(line: String) {
        failures += line
    }

    fun slow(line: String) {
        slowActions += line
    }

    fun recovery(line: String) {
        recoveries += line
    }

    fun note(line: String) {
        notes += line
    }

    fun render(stopReason: String, stuckAt: String): String = buildString {
        append("Run report\n")
        append("stop: ").append(stopReason.ifBlank { "done" }).append('\n')
        append("steps used: ").append(stepsUsed).append('\n')
        append("retries: ").append(retries).append('\n')
        append("failures: ").append(if (failures.isEmpty()) "none" else failures.joinToString("; ")).append('\n')
        append("slow actions: ").append(if (slowActions.isEmpty()) "none" else slowActions.joinToString("; ")).append('\n')
        append("recoveries: ").append(if (recoveries.isEmpty()) "none" else recoveries.joinToString("; ")).append('\n')
        if (stuckAt.isNotBlank()) append("stuck: ").append(stuckAt).append('\n')
        if (notes.isNotEmpty()) append("notes: ").append(notes.joinToString("; "))
    }.trim()
}
