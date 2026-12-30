package dev.sevin.ctrl.inference

import android.content.ComponentCallbacks2
import android.content.Context
import android.net.Uri
import android.os.Handler
import android.os.Looper
import dev.sevin.ctrl.HostBridge
import dev.sevin.ctrl.provider.ProviderId
import dev.sevin.ctrl.settings.SecureSettings

class EngineManager(private val context: Context) {
    val llama = LlamaCppEngine(context)
    val store = ModelStore(context)
    val stubs: List<InferenceEngine> = listOf(
        MediaPipeEngine(),
        LiteRtLmEngine(),
        MlcEngine(),
        QnnEngine(),
    )

    private val handler = Handler(Looper.getMainLooper())
    private var idleUnload: Runnable? = null

    @Volatile
    var holdWarm: Boolean = false

    @Volatile
    var lastServerReachable: Boolean = true
        private set

    @Volatile
    var lastDecision: FallbackDecision = FallbackDecision(ProviderId.WAERHOUSE, false, "start")
        private set

    fun onLowMemory(level: Int) {
        if (holdWarm) return
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            Thread { kotlinx.coroutines.runBlocking { llama.unload() } }.start()
        }
    }

    fun touch() {
        idleUnload?.let { handler.removeCallbacks(it) }
        if (holdWarm) return
        val task = Runnable {
            if (!holdWarm) Thread { kotlinx.coroutines.runBlocking { llama.unload() } }.start()
        }
        idleUnload = task
        handler.postDelayed(task, IDLE_MS)
    }

    private var lastProbeAtMs: Long = 0L

    fun refreshDecision(
        settings: SecureSettings,
        probeServer: Boolean = true,
        minIntervalMs: Long = 0L,
    ): FallbackDecision {
        val origin = settings.currentConfig().baseUrl.ifBlank { HostBridge.origin() }
        val now = android.os.SystemClock.elapsedRealtime()
        val due = minIntervalMs <= 0L || now - lastProbeAtMs >= minIntervalMs
        if (probeServer && due && settings.fallbackMode != FallbackMode.ALWAYS_LOCAL) {
            lastServerReachable = ServerHealth.reachable(origin)
            lastProbeAtMs = now
        }
        val localReady = llama.available && store.ready(settings.localModelId, settings.ggufUri)
        lastDecision = FallbackSwitcher.decide(
            selected = settings.selectedProvider,
            mode = settings.fallbackMode,
            serverReachable = lastServerReachable,
            localReady = localReady,
        )
        return lastDecision
    }

    fun localReady(settings: SecureSettings): Boolean =
        llama.available && store.ready(settings.localModelId, settings.ggufUri)

    suspend fun ensureLoaded(settings: SecureSettings) {
        val path = resolveModelPath(settings)
        if (path.isBlank()) throw IllegalStateException("Download or import a GGUF on the Local model screen")
        GgufFiles.requireGguf(path)
        val layers = gpuLayersFor(settings)
        val same = llama.isLoaded &&
            lastLoadedPath == path &&
            lastLoadedCtx == settings.contextSize &&
            lastLoadedThreads == settings.threads &&
            lastLoadedLayers == layers
        if (!same) {
            llama.load(
                EngineLoadConfig(
                    modelPath = path,
                    contextSize = settings.contextSize,
                    threads = settings.threads,
                    gpuLayers = layers,
                ),
            )
            lastLoadedPath = path
            lastLoadedCtx = settings.contextSize
            lastLoadedThreads = settings.threads
            lastLoadedLayers = layers
        }
        touch()
    }

    fun gpuLayersFor(settings: SecureSettings): Int {
        return when (settings.localBackend) {
            "cpu" -> 0
            "vulkan" -> if (settings.gpuLayers > 0) settings.gpuLayers else 99
            else -> 0
        }
    }

    fun vulkanLibraryPresent(): Boolean {
        return try {
            System.loadLibrary("ggml-vulkan")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    private var lastLoadedPath: String = ""
    private var lastLoadedCtx: Int = 0
    private var lastLoadedThreads: Int = 0
    private var lastLoadedLayers: Int = -1

    private fun resolveModelPath(settings: SecureSettings): String {
        if (settings.ggufUri.startsWith("content:") || settings.ggufUri.startsWith("/proc/")) {
            return resolveGgufPath(settings)
        }
        val selected = store.pathForSelection(settings.localModelId, settings.ggufUri)
        if (selected.isNotBlank() && !selected.startsWith("/proc/")) return selected
        return resolveGgufPath(settings)
    }

    private fun resolveGgufPath(settings: SecureSettings): String {
        val uriString = settings.ggufUri
        if (uriString.isBlank()) return ""
        if (uriString.startsWith("/") && !uriString.startsWith("/proc/")) return uriString
        val copied = GgufFiles.importUri(context, Uri.parse(uriString))
        settings.ggufUri = copied.absolutePath
        settings.localModelId = "imported"
        return copied.absolutePath
    }

    companion object {
        const val IDLE_MS = 90_000L
    }
}
