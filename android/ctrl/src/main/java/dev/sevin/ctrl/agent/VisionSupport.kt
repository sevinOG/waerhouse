package dev.sevin.ctrl.agent

import dev.sevin.ctrl.provider.ProviderId
import dev.sevin.ctrl.provider.ProviderParsers
import org.json.JSONArray
import org.json.JSONObject

object VisionSupport {
    fun isVisionCapable(provider: ProviderId, model: String, cachedModelsJson: String): Boolean {
        if (provider == ProviderId.LOCAL || model.isBlank()) return false
        if (cachedModelsJson.isNotBlank()) {
            try {
                val match = ProviderParsers.parseModels(provider, cachedModelsJson)
                    .firstOrNull { it.id == model }
                if (match != null) return match.vision
            } catch (_: Exception) {
            }
        }
        return looksLikeVisionModel(model)
    }

    fun looksLikeVisionModel(model: String): Boolean {
        val id = model.lowercase()
        if (id.contains("vision")) return true
        if (id.contains("gpt-4o") || id.contains("gpt-4.1") || id.contains("gemini")) return true
        if (id.startsWith("grok-4") || id.startsWith("grok-2-vision") || id.contains("grok-2-vision")) return true
        return false
    }
}

object VisionPayload {
    fun attach(messages: JSONArray, jpegB64: String): JSONArray {
        if (messages.length() == 0) return messages
        val last = messages.getJSONObject(messages.length() - 1)
        val text = when (val content = last.opt("content")) {
            is String -> content
            else -> last.optString("content")
        }
        val parts = JSONArray()
            .put(JSONObject().put("type", "text").put("text", text))
            .put(
                JSONObject()
                    .put("type", "image_url")
                    .put("image_url", JSONObject().put("url", "data:image/jpeg;base64,$jpegB64")),
            )
        last.put("content", parts)
        return messages
    }

    fun hasJpegDataUrl(messages: JSONArray): Boolean {
        if (messages.length() == 0) return false
        val content = messages.getJSONObject(messages.length() - 1).opt("content")
        if (content !is JSONArray) return false
        for (i in 0 until content.length()) {
            val part = content.optJSONObject(i) ?: continue
            val url = part.optJSONObject("image_url")?.optString("url").orEmpty()
            if (url.startsWith("data:image/jpeg;base64,") && url.length > 30) return true
        }
        return false
    }
}
