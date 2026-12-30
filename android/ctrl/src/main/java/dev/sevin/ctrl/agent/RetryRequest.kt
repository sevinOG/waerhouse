package dev.sevin.ctrl.agent

object RetryRequest {
    private val PHRASES = listOf(
        "try again",
        "try that again",
        "retry",
        "resume",
        "do it again",
        "do that again",
        "please retry",
        "please try again",
        "continue",
        "please continue",
        "keep going",
        "go on",
    )

    fun isRetry(text: String): Boolean {
        val normalized = text.trim().lowercase()
            .trimEnd('.', '!', '?')
            .replace(Regex("\\s+"), " ")
        if (normalized.isEmpty()) return false
        return PHRASES.any { normalized == it || normalized.startsWith("$it ") }
    }

    fun resolve(userText: String, lastRequest: String): String {
        return if (isRetry(userText) && lastRequest.isNotBlank()) lastRequest else userText
    }
}
