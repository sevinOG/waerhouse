package dev.sevin.ctrl.provider

import org.json.JSONArray
import org.json.JSONObject
import java.net.URI

/**
 * Parses provider config, model catalogs, and key-check responses.
 * OpenRouter's public /models list is never treated as a successful key check.
 */
object ProviderParsers {

    fun validateConfig(config: ProviderConfig): String? {
        return when (config.provider) {
            ProviderId.LOCAL -> if (config.ggufUri.isBlank()) "Download or import a GGUF" else null
            ProviderId.WAERHOUSE -> {
                if (config.baseUrl.isBlank()) "Connect this phone to your Waerhouse PC first"
                else if (!isAllowedBackendUrl(config.baseUrl)) {
                    "Base URL must be http(s). Plain HTTP is intended for Tailscale 100.x or *.ts.net hosts."
                } else null
            }
            else -> if (config.apiKey.isBlank()) "Enter an API key" else null
        }
    }

    fun isAllowedBackendUrl(raw: String): Boolean {
        return try {
            val uri = URI(raw.trim())
            val scheme = uri.scheme?.lowercase() ?: return false
            if (scheme != "http" && scheme != "https") return false
            val host = uri.host ?: return false
            if (scheme == "https") return true
            isTailscaleHost(host) || host == "localhost" || host == "127.0.0.1" || host == "10.0.2.2"
        } catch (_: Exception) {
            false
        }
    }

    fun isTailscaleHost(host: String): Boolean {
        val h = host.lowercase().trimEnd('.')
        if (h.endsWith(".ts.net") || h == "ts.net") return true
        val parts = h.split('.')
        if (parts.size == 4 && parts[0] == "100") {
            return parts.all { it.toIntOrNull() in 0..255 }
        }
        return false
    }

    fun parseModels(provider: ProviderId, body: String): List<ModelInfo> {
        val root = JSONObject(body)
        val array: JSONArray = when {
            root.has("data") -> root.optJSONArray("data") ?: JSONArray()
            root.has("models") -> root.optJSONArray("models") ?: JSONArray()
            else -> JSONArray()
        }
        val out = mutableListOf<ModelInfo>()
        for (i in 0 until array.length()) {
            val obj = array.optJSONObject(i) ?: continue
            val id = obj.optString("id").ifBlank { obj.optString("name") }
            if (id.isBlank()) continue
            if (!isChatCapable(obj)) continue
            val name = obj.optString("name").ifBlank { id }
            out += ModelInfo(id = id, name = name, vision = reportsVision(obj))
        }
        return out.distinctBy { it.id }
    }

    fun reportsVision(obj: JSONObject): Boolean {
        if (modalitiesContainImage(obj.optJSONArray("input_modalities"))) return true
        val architecture = obj.optJSONObject("architecture")
        if (architecture != null) {
            if (modalitiesContainImage(architecture.optJSONArray("input_modalities"))) return true
            val modality = architecture.optString("modality")
            if (modality.contains("image", ignoreCase = true)) return true
        }
        val caps = obj.optJSONObject("capabilities")
        if (caps != null) {
            if (caps.optBoolean("vision", false) || caps.optBoolean("image", false)) return true
            if (modalitiesContainImage(caps.optJSONArray("input_modalities"))) return true
        }
        if (obj.optBoolean("vision", false)) return true
        // xAI /models uses prompt_image_token_price > 0 for image-capable language models.
        if (obj.has("prompt_image_token_price") && obj.optLong("prompt_image_token_price") > 0L) return true
        val metadata = obj.optJSONObject("metadata")
        if (metadata != null && reportsVision(metadata)) return true
        return false
    }

    fun parseKeyCheck(provider: ProviderId, httpCode: Int, body: String): KeyCheckResult {
        if (httpCode == 401 || httpCode == 403) {
            return KeyCheckResult(false, "Key rejected (HTTP $httpCode)", httpCode)
        }
        if (provider == ProviderId.OPENROUTER) {
            // Success requires the authenticated /key payload, not a model catalog.
            if (httpCode in 200..299) {
                return try {
                    val data = JSONObject(body).optJSONObject("data")
                    if (data != null && (data.has("label") || data.has("usage") || data.has("limit"))) {
                        KeyCheckResult(true, "OpenRouter key accepted", httpCode)
                    } else {
                        KeyCheckResult(false, "OpenRouter key check returned an unexpected body", httpCode)
                    }
                } catch (_: Exception) {
                    KeyCheckResult(false, "OpenRouter key check returned non-JSON", httpCode)
                }
            }
            return KeyCheckResult(false, "OpenRouter key check failed (HTTP $httpCode)", httpCode)
        }
        if (provider == ProviderId.WAERHOUSE) {
            return if (httpCode in 200..499 && httpCode != 401 && httpCode != 403) {
                KeyCheckResult(true, "Reached local server (HTTP $httpCode)", httpCode)
            } else {
                KeyCheckResult(false, "Local server check failed (HTTP $httpCode)", httpCode)
            }
        }
        if (httpCode in 200..299) {
            // Authenticated model lists for xAI/Groq/Meta require a valid key (401 without).
            return try {
                JSONObject(body)
                KeyCheckResult(true, "Key accepted", httpCode)
            } catch (_: Exception) {
                KeyCheckResult(false, "Provider returned non-JSON", httpCode)
            }
        }
        return KeyCheckResult(false, "Key check failed (HTTP $httpCode)", httpCode)
    }

    fun looksLikePublicModelCatalog(body: String): Boolean {
        return try {
            val root = JSONObject(body)
            root.has("data") && !root.has("error") && root.optJSONArray("data") != null
        } catch (_: Exception) {
            false
        }
    }

    private fun modalitiesContainImage(arr: JSONArray?): Boolean {
        if (arr == null) return false
        for (i in 0 until arr.length()) {
            val v = arr.optString(i)
            if (v.equals("image", true) || v.equals("vision", true)) return true
        }
        return false
    }

    private fun isChatCapable(obj: JSONObject): Boolean {
        val outputs = obj.optJSONArray("output_modalities")
        if (outputs != null && outputs.length() > 0) {
            var text = false
            for (i in 0 until outputs.length()) {
                if (outputs.optString(i).equals("text", true)) text = true
            }
            if (!text) return false
        }
        val inputs = obj.optJSONArray("input_modalities")
        if (inputs != null && inputs.length() > 0) {
            var text = false
            for (i in 0 until inputs.length()) {
                if (inputs.optString(i).equals("text", true)) text = true
            }
            if (!text) return false
        }
        return true
    }
}
