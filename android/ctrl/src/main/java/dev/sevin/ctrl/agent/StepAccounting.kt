package dev.sevin.ctrl.agent

object StepAccounting {
    fun countsAsStep(call: ToolCall): Boolean =
        call !is ToolCall.Wait && call !is ToolCall.WaitFor

    fun isFailedParse(turn: ParsedTurn): Boolean {
        if (turn.parseError != null) return true
        if (turn.calls.isNotEmpty()) return false
        val text = turn.assistantText.trim()
        if (text.isEmpty()) return true
        return text.startsWith("{") || text.startsWith("[") ||
            text.contains("\"tool\"") || text.contains("\"tool_calls\"")
    }
}
