package dev.sevin.ctrl.agent

object BatchActions {
    const val MAX_PER_TURN = 5

    fun take(calls: List<ToolCall>): List<ToolCall> = calls.take(MAX_PER_TURN)

    fun countsAsStep(calls: List<ToolCall>): Boolean =
        take(calls).any { StepAccounting.countsAsStep(it) }
}
