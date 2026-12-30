package dev.sevin.ctrl.phone

/** One phone-control run at a time, shared by every chat head. */
object PhoneRunGate {
    @Volatile
    var agentId: String = ""
        private set

    @Volatile
    var chatId: String = ""
        private set

    @Volatile
    var progress: String = ""

    val running: Boolean get() = agentId.isNotBlank()

    @Synchronized
    fun begin(agent: String, chat: String): Boolean {
        if (agentId.isNotBlank() && agentId != agent) return false
        agentId = agent
        chatId = chat
        return true
    }

    @Synchronized
    fun finish(agent: String) {
        if (agentId == agent || agent.isBlank()) {
            agentId = ""
            chatId = ""
            progress = ""
        }
    }
}
