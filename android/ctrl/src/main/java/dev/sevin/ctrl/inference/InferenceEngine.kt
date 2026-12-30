package dev.sevin.ctrl.inference

data class EngineLoadConfig(
    val modelPath: String,
    val contextSize: Int = 4096,
    val threads: Int = 4,
    val gpuLayers: Int = 0,
)

data class ChatTurn(
    val role: String,
    val content: String,
)

data class GenerateRequest(
    val messages: List<ChatTurn>,
    val grammar: String? = null,
    val maxTokens: Int = 512,
    val temperature: Float = 0.2f,
)

sealed class GenerateEvent {
    data class Token(val text: String) : GenerateEvent()
    data class Completed(val text: String) : GenerateEvent()
    data class Failed(val message: String) : GenerateEvent()
}

data class EngineStats(
    val loaded: Boolean,
    val backend: String,
    val rssBytes: Long = 0,
    val thermalStatus: String = "unknown",
    val contextSize: Int = 0,
    val threads: Int = 0,
    val gpuLayers: Int = 0,
)

/**
 * On-device inference backend. llama.cpp is the v0.1 implementation.
 * Other runtimes implement the same surface later.
 */
interface InferenceEngine {
    val id: String
    val displayName: String
    val available: Boolean
    val supportsGrammar: Boolean
    val supportsVision: Boolean
    val isLoaded: Boolean

    suspend fun load(config: EngineLoadConfig)
    suspend fun unload()
    suspend fun generate(request: GenerateRequest, onEvent: (GenerateEvent) -> Unit)
    fun stats(): EngineStats
}

class EngineUnavailableException(message: String) : IllegalStateException(message)
