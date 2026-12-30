package dev.sevin.ctrl.inference

/** ChatML fallback when the GGUF has no template llama.cpp can apply. */
object ChatPrompt {
    fun chatMl(messages: List<ChatTurn>): String {
        val sb = StringBuilder()
        for (m in messages) {
            val role = when (m.role) {
                "assistant", "system", "user" -> m.role
                else -> "user"
            }
            sb.append("<|im_start|>").append(role).append('\n')
            sb.append(m.content).append("<|im_end|>\n")
        }
        sb.append("<|im_start|>assistant\n")
        return sb.toString()
    }
}
