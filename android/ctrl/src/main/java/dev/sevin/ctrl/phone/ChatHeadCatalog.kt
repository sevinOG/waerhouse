package dev.sevin.ctrl.phone

import dev.sevin.ctrl.HostBridge
import org.json.JSONArray

/** Agents for the expanded chat-head bar: the open chat first, then recent chats, cap 5. */
object ChatHeadCatalog {
    @Volatile
    var agents: List<HeadAgent> = emptyList()
        private set

    @Volatile
    var heads: List<HeadAgent> = emptyList()
        private set

    fun refresh() {
        val next = PhoneApi.agents()
        if (next.isNotEmpty()) agents = next
        heads = recent()
    }

    /** Call off the main thread. Uses the last agent list and the chat order. */
    fun recent(limit: Int = 5): List<HeadAgent> {
        val all = agents
        if (all.isEmpty()) return emptyList()
        val byId = all.associateBy { it.id }
        val ordered = linkedSetOf<String>()
        val current = HostBridge.currentAgentId
        if (current.isNotBlank()) ordered.add(current)
        val chats = runCatching { PhoneApi.chats() }.getOrDefault(JSONArray())
        val rows = buildList {
            for (i in 0 until chats.length()) {
                chats.optJSONObject(i)?.let { add(it) }
            }
        }.sortedByDescending { it.optString("updated_at") }
        for (chat in rows) {
            val ids = chat.optJSONArray("agent_ids") ?: continue
            for (i in 0 until ids.length()) {
                val id = ids.optString(i)
                if (id.isNotBlank()) ordered.add(id)
            }
        }
        val picked = ordered.mapNotNull { byId[it] }.take(limit)
        return picked.ifEmpty { all.take(limit) }
    }

    fun find(id: String): HeadAgent? = agents.firstOrNull { it.id == id }

    fun status(id: String): String = PhoneApi.agentStatus(id)
}
