package dev.sevin.ctrl.inference

class FakeInferenceEngine(
    private val reply: String = """{"tool":"done","arguments":{"summary":"ok"}}""",
) : InferenceEngine {
    override val id: String = "fake"
    override val displayName: String = "Fake"
    override val available: Boolean = true
    override val supportsGrammar: Boolean = true
    override val supportsVision: Boolean = false
    override var isLoaded: Boolean = false
        private set

    var lastConfig: EngineLoadConfig? = null
        private set
    var lastRequest: GenerateRequest? = null
        private set
    var unloadCount: Int = 0
        private set

    override suspend fun load(config: EngineLoadConfig) {
        lastConfig = config
        isLoaded = true
    }

    override suspend fun unload() {
        isLoaded = false
        unloadCount += 1
    }

    override suspend fun generate(request: GenerateRequest, onEvent: (GenerateEvent) -> Unit) {
        lastRequest = request
        if (!isLoaded) {
            onEvent(GenerateEvent.Failed("not loaded"))
            return
        }
        onEvent(GenerateEvent.Token(reply))
        onEvent(GenerateEvent.Completed(reply))
    }

    override fun stats(): EngineStats = EngineStats(
        loaded = isLoaded,
        backend = id,
        rssBytes = 1024,
        thermalStatus = "none",
        contextSize = lastConfig?.contextSize ?: 0,
        threads = lastConfig?.threads ?: 0,
        gpuLayers = lastConfig?.gpuLayers ?: 0,
    )
}
