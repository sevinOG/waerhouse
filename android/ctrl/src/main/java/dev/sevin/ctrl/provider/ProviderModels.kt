package dev.sevin.ctrl.provider

enum class ProviderId(val storageKey: String, val displayName: String) {
    XAI("xai", "xAI (Grok)"),
    META("meta", "Meta (Llama / Muse)"),
    GROQ("groq", "Groq"),
    OPENROUTER("openrouter", "OpenRouter"),
    WAERHOUSE("waerhouse", "Waerhouse / local PC"),
    LOCAL("local", "Local (on-device)");

    companion object {
        fun fromStorage(value: String?): ProviderId =
            entries.firstOrNull { it.storageKey == value } ?: WAERHOUSE
    }
}

data class ModelInfo(
    val id: String,
    val name: String = id,
    val vision: Boolean = false,
)

data class ProviderConfig(
    val provider: ProviderId,
    val apiKey: String = "",
    val model: String = "",
    val baseUrl: String = "",
    val ggufUri: String = "",
    val contextSize: Int = 4096,
    val threads: Int = 4,
    val gpuLayers: Int = 0,
)

data class KeyCheckResult(
    val ok: Boolean,
    val message: String,
    val httpCode: Int? = null,
)

object ProviderEndpoints {
    const val XAI_BASE = "https://api.grok.com/v1"
    const val META_BASE = "https://api.meta.ai/v1"
    const val GROQ_BASE = "https://api.groq.com/openai/v1"
    const val OPENROUTER_BASE = "https://openrouter.ai/api/v1"
    const val OPENROUTER_KEY = "https://openrouter.ai/api/v1/key"

    fun chatBase(config: ProviderConfig): String = when (config.provider) {
        ProviderId.XAI -> XAI_BASE
        ProviderId.META -> META_BASE
        ProviderId.GROQ -> GROQ_BASE
        ProviderId.OPENROUTER -> OPENROUTER_BASE
        ProviderId.WAERHOUSE -> waerhouseChatBase(config.baseUrl)
        ProviderId.LOCAL -> ""
    }

    fun modelsUrl(config: ProviderConfig): String = when (config.provider) {
        ProviderId.XAI -> "$XAI_BASE/language-models"
        ProviderId.META -> "$META_BASE/models"
        ProviderId.GROQ -> "$GROQ_BASE/models"
        ProviderId.OPENROUTER -> "$OPENROUTER_BASE/models"
        ProviderId.WAERHOUSE -> waerhouseModelsUrl(config.baseUrl)
        ProviderId.LOCAL -> ""
    }

    fun keyCheckUrl(config: ProviderConfig): String = when (config.provider) {
        ProviderId.OPENROUTER -> OPENROUTER_KEY
        ProviderId.XAI -> "$XAI_BASE/models"
        ProviderId.META -> "$META_BASE/models"
        ProviderId.GROQ -> "$GROQ_BASE/models"
        ProviderId.WAERHOUSE -> waerhouseModelsUrl(config.baseUrl)
        ProviderId.LOCAL -> ""
    }

    fun chatUrl(config: ProviderConfig): String {
        val base = chatBase(config).trimEnd('/')
        return if (config.provider == ProviderId.WAERHOUSE && usesPhoneControl(config.baseUrl)) {
            "$base/chat"
        } else {
            "$base/chat/completions"
        }
    }

    fun usesPhoneControl(raw: String): Boolean {
        val url = raw.trim().trimEnd('/')
        if (url.isEmpty()) return false
        if (url.endsWith("/v1") || url.contains("/v1/")) return false
        return true
    }

    fun waerhouseChatBase(raw: String): String {
        val url = raw.trim().trimEnd('/')
        if (url.isEmpty()) return url
        return if (usesPhoneControl(url)) "$url/api/v1/phone-control" else normalizeBase(url)
    }

    fun waerhouseModelsUrl(raw: String): String {
        val url = raw.trim().trimEnd('/')
        if (url.isEmpty()) return url
        return if (usesPhoneControl(url)) "$url/api/v1/phone-control/models" else normalizeBase(url) + "/models"
    }

    fun normalizeBase(raw: String): String {
        var url = raw.trim().trimEnd('/')
        if (url.isEmpty()) return url
        if (!url.endsWith("/v1")) url += "/v1"
        return url
    }
}
