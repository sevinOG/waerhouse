package dev.sevin.ctrl.phone

import dev.sevin.ctrl.HostBridge
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URL

data class HeadAgent(
    val id: String,
    val name: String,
    val avatarUrl: String?,
)

/** Small client for the chat-head panel and the phone-tool poller. */
object PhoneApi {
    fun agents(): List<HeadAgent> {
        val raw = get("/api/v1/agents") ?: return emptyList()
        val array = JSONArray(raw)
        return buildList {
            for (i in 0 until array.length()) {
                val row = array.optJSONObject(i) ?: continue
                val id = row.optString("id")
                if (id.isBlank()) continue
                add(
                    HeadAgent(
                        id = id,
                        name = row.optString("name").ifBlank { "Agent" },
                        avatarUrl = row.optString("avatar_url").takeIf { it.isNotBlank() && it != "null" },
                    ),
                )
            }
        }
    }

    fun chats(): JSONArray = JSONArray(get("/api/v1/chats") ?: "[]")

    fun agentStatus(agentId: String): String {
        if (agentId.isBlank()) return ""
        val raw = get("/api/v1/agents") ?: return ""
        val array = JSONArray(raw)
        for (i in 0 until array.length()) {
            val row = array.optJSONObject(i) ?: continue
            if (row.optString("id") == agentId) return row.optString("status")
        }
        return ""
    }

    fun dmFor(agentId: String): String {
        val chats = chats()
        for (i in 0 until chats.length()) {
            val chat = chats.optJSONObject(i) ?: continue
            if (chat.optString("kind") != "dm") continue
            val ids = chat.optJSONArray("agent_ids") ?: continue
            if (ids.length() == 1 && ids.optString(0) == agentId) return chat.optString("id")
        }
        val created = post("/api/v1/chats", JSONObject().put("kind", "dm").put("agent_ids", JSONArray().put(agentId)).put("title", ""))
        return JSONObject(created ?: "{}").optJSONObject("chat")?.optString("id").orEmpty()
    }

    fun messages(chatId: String): String {
        val raw = get("/api/v1/chats/${chatId}/messages?limit=20") ?: return ""
        val rows = JSONObject(raw).optJSONArray("messages") ?: return ""
        return buildString {
            for (i in 0 until rows.length()) {
                val row = rows.optJSONObject(i) ?: continue
                val who = row.optJSONObject("author")?.optString("name").orEmpty().ifBlank { "Chat" }
                val text = row.optString("text")
                if (text.isBlank()) continue
                if (isNotEmpty()) append("\n\n")
                append(who).append(": ").append(text)
            }
        }
    }

    fun send(chatId: String, text: String): Boolean {
        val body = JSONObject().put("text", text).put("client_id", "head-${System.currentTimeMillis()}")
        return post("/api/v1/chats/$chatId/messages", body, phone = true) != null
    }

    fun stopChat(chatId: String) {
        post("/api/v1/chats/$chatId/stop", JSONObject(), phone = true)
    }

    fun claimJob(): JSONObject? {
        val raw = get("/api/v1/phone/job") ?: return null
        return JSONObject(raw).optJSONObject("job")
    }

    fun finishJob(id: String, result: String) {
        post("/api/v1/phone/result", JSONObject().put("id", id).put("result", result), phone = true)
    }

    fun stopPhone() {
        post("/api/v1/phone/stop", JSONObject(), phone = true)
    }

    private fun get(path: String): String? = request("GET", path, null, phone = false)

    private fun post(path: String, body: JSONObject, phone: Boolean = false): String? =
        request("POST", path, body.toString(), phone)

    private fun request(method: String, path: String, body: String?, phone: Boolean): String? {
        val origin = HostBridge.origin()
        val token = HostBridge.token()
        if (origin.isBlank() || token.isBlank()) return null
        return try {
            val conn = (URL(origin + path).openConnection() as HttpURLConnection).apply {
                requestMethod = method
                connectTimeout = 5000
                readTimeout = 15000
                setRequestProperty("Authorization", "Bearer $token")
                setRequestProperty("Accept", "application/json")
                if (phone) setRequestProperty("X-Waerhouse-Phone", "1")
                if (body != null) {
                    doOutput = true
                    setRequestProperty("Content-Type", "application/json")
                    outputStream.use { it.write(body.toByteArray()) }
                }
            }
            val stream = if (conn.responseCode in 200..299) conn.inputStream else conn.errorStream
            stream?.bufferedReader()?.use { it.readText() }?.takeIf { conn.responseCode in 200..299 }
        } catch (_: Exception) {
            null
        }
    }
}
