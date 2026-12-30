package dev.sevin.ctrl.inference

/**
 * Drop-in points for later runtimes. llama.cpp is the runtime in this APK.
 */
abstract class UnavailableEngine(
    override val id: String,
    override val displayName: String,
) : InferenceEngine {
    override val available: Boolean = false
    override val supportsGrammar: Boolean = false
    override val supportsVision: Boolean = false
    override val isLoaded: Boolean = false

    override suspend fun load(config: EngineLoadConfig) {
        throw EngineUnavailableException("$displayName is not implemented in CTRL v0.1")
    }

    override suspend fun unload() = Unit

    override suspend fun generate(request: GenerateRequest, onEvent: (GenerateEvent) -> Unit) {
        onEvent(GenerateEvent.Failed("$displayName is not implemented in CTRL v0.1"))
    }

    override fun stats(): EngineStats = EngineStats(loaded = false, backend = id)
}

class MediaPipeEngine : UnavailableEngine("mediapipe", "MediaPipe / LiteRT-LM")
class LiteRtLmEngine : UnavailableEngine("litert-lm", "LiteRT-LM")
class MlcEngine : UnavailableEngine("mlc", "MLC")
class QnnEngine : UnavailableEngine("qnn", "Qualcomm QNN / NPU")
