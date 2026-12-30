package dev.sevin.ctrl.inference

import android.app.ActivityManager
import android.content.Context
import android.os.Build
import android.os.PowerManager
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext

class LlamaCppEngine(private val context: Context) : InferenceEngine {
    override val id: String = "llama.cpp"
    override val displayName: String = "llama.cpp"
    override val available: Boolean get() = LlamaNative.loadedLibrary
    override val supportsGrammar: Boolean = true
    override val supportsVision: Boolean = false

    @Volatile
    override var isLoaded: Boolean = false
        private set

    private val mutex = Mutex()
    private var lastConfig: EngineLoadConfig? = null

    @Volatile
    var lastStats: String = ""
        private set

    init {
        if (LlamaNative.loadedLibrary) {
            runCatching { LlamaNative.nativeInit() }
        }
    }

    override suspend fun load(config: EngineLoadConfig) = mutex.withLock {
        withContext(Dispatchers.IO) {
            if (!LlamaNative.loadedLibrary) {
                throw EngineUnavailableException("llama.cpp native library is not loaded on this ABI")
            }
            if (isLoaded) LlamaNative.nativeUnload()
            var layers = config.gpuLayers
            var ok = LlamaNative.nativeLoad(
                config.modelPath,
                config.contextSize,
                config.threads,
                layers,
            )
            if (!ok && layers > 0) {
                layers = 0
                ok = LlamaNative.nativeLoad(
                    config.modelPath,
                    config.contextSize,
                    config.threads,
                    0,
                )
            }
            if (!ok) throw IllegalStateException("Failed to load GGUF: ${config.modelPath}")
            lastConfig = config.copy(gpuLayers = layers)
            isLoaded = true
        }
    }

    override suspend fun unload() = mutex.withLock {
        withContext(Dispatchers.IO) {
            if (LlamaNative.loadedLibrary) LlamaNative.nativeUnload()
            isLoaded = false
        }
    }

    override suspend fun generate(request: GenerateRequest, onEvent: (GenerateEvent) -> Unit) {
        mutex.withLock {
            withContext(Dispatchers.IO) {
                if (!isLoaded) {
                    onEvent(GenerateEvent.Failed("Local model is not loaded"))
                    return@withContext
                }
                val prompt = formatPrompt(request.messages)
                try {
                    val text = LlamaNative.nativeGenerate(
                        prompt,
                        request.grammar,
                        request.maxTokens,
                        request.temperature,
                    ) { piece -> onEvent(GenerateEvent.Token(piece)) }
                    lastStats = LlamaNative.nativeLastStats()
                    onEvent(GenerateEvent.Completed(text))
                } catch (e: Exception) {
                    onEvent(GenerateEvent.Failed(e.message ?: "generate failed"))
                }
            }
        }
    }

    fun stop() {
        if (LlamaNative.loadedLibrary) LlamaNative.nativeStop()
    }

    override fun stats(): EngineStats {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mem = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mem)
        val thermal = if (Build.VERSION.SDK_INT >= 29) {
            val pm = context.getSystemService(Context.POWER_SERVICE) as PowerManager
            when (pm.currentThermalStatus) {
                PowerManager.THERMAL_STATUS_NONE -> "none"
                PowerManager.THERMAL_STATUS_LIGHT -> "light"
                PowerManager.THERMAL_STATUS_MODERATE -> "moderate"
                PowerManager.THERMAL_STATUS_SEVERE -> "severe"
                PowerManager.THERMAL_STATUS_CRITICAL -> "critical"
                PowerManager.THERMAL_STATUS_EMERGENCY -> "emergency"
                PowerManager.THERMAL_STATUS_SHUTDOWN -> "shutdown"
                else -> "unknown"
            }
        } else {
            "unsupported"
        }
        val rss = if (LlamaNative.loadedLibrary) LlamaNative.nativeRssBytes() else 0L
        val cfg = lastConfig
        return EngineStats(
            loaded = isLoaded,
            backend = if (LlamaNative.loadedLibrary) {
                runCatching { LlamaNative.nativeBackend() }.getOrDefault(id)
            } else {
                id
            },
            rssBytes = rss,
            thermalStatus = thermal,
            contextSize = cfg?.contextSize ?: 0,
            threads = cfg?.threads ?: 0,
            gpuLayers = cfg?.gpuLayers ?: 0,
        )
    }

    companion object {
        fun formatPrompt(messages: List<ChatTurn>): String {
            if (LlamaNative.loadedLibrary) {
                val templated = runCatching {
                    LlamaNative.nativeApplyTemplate(
                        messages.map { it.role }.toTypedArray(),
                        messages.map { it.content }.toTypedArray(),
                    )
                }.getOrDefault("")
                if (templated.isNotBlank()) return templated
            }
            return ChatPrompt.chatMl(messages)
        }

        const val TOOL_GRAMMAR = """
root ::= ws (object | array) ws
array ::= "[" ws object (ws "," ws object){0,4} ws "]"
object ::= "{" ws toolpair (ws "," ws pair)* ws "}"
toolpair ::= "\"tool\"" ws ":" ws toolname
toolname ::= "\"tap\"" | "\"type\"" | "\"swipe\"" | "\"scroll\"" | "\"global\"" | "\"open_app\"" | "\"launch_app\"" | "\"open_url\"" | "\"download_url\"" | "\"scroll_to\"" | "\"wait_for\"" | "\"wait\"" | "\"screenshot\"" | "\"ask_user\"" | "\"done\"" | "\"reply\"" | "\"diagnostics\""
pair ::= key ws ":" ws value
key ::= "\"" [a-zA-Z_] [a-zA-Z0-9_]* "\""
value ::= string | number | args | "true" | "false" | "null"
args ::= "{" ws (argpair (ws "," ws argpair)*)? ws "}"
argpair ::= key ws ":" ws (string | number | "true" | "false" | "null")
string ::= "\"" schar* "\""
schar ::= [^"\\\n\r] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F])
number ::= "-"? [0-9]+ ("." [0-9]+)?
ws ::= [ \t\n]*
"""
    }
}
