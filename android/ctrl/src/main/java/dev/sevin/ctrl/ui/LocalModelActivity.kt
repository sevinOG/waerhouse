package dev.sevin.ctrl.ui

import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.inference.CatalogModel
import dev.sevin.ctrl.inference.GenerateEvent
import dev.sevin.ctrl.inference.GenerateRequest
import dev.sevin.ctrl.inference.ChatTurn
import dev.sevin.ctrl.inference.ModelCatalog
import dev.sevin.ctrl.inference.ModelDownloader
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class LocalModelActivity : AppCompatActivity() {
    private val settings get() = CtrlApp.instance.runtime.settings
    private val downloader by lazy { ModelDownloader(this) }
    private val handler = Handler(Looper.getMainLooper())
    private lateinit var status: TextView
    private var verifying = false

    private val importGguf = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { dev.sevin.ctrl.inference.GgufFiles.importUri(this@LocalModelActivity, uri) }
            }
            val file = result.getOrNull()
            if (file != null) {
                settings.ggufUri = file.absolutePath
                settings.localModelId = "imported"
                status.text = "Imported ${file.name}"
            } else {
                status.text = result.exceptionOrNull()?.message ?: "Could not import that file"
            }
            renderModels()
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_local_model)
        status = findViewById(R.id.localStatus)
        findViewById<Button>(R.id.btnImportGguf).setOnClickListener {
            importGguf.launch(arrayOf("*/*"))
        }
        findViewById<Button>(R.id.btnBenchmark).setOnClickListener { benchmark() }
        renderModels()
        handler.post(poll)
        if (intent.getBooleanExtra(EXTRA_BENCHMARK, false)) benchmark()
    }

    override fun onDestroy() {
        handler.removeCallbacks(poll)
        super.onDestroy()
    }

    private val poll = object : Runnable {
        override fun run() {
            ModelCatalog.recommended.forEach { model ->
                val progress = downloader.progress(model)
                if (progress.status == "running" || progress.status == "pending" || progress.status == "paused") {
                    val pct = if (progress.total > 0) (progress.bytes * 100 / progress.total) else 0
                    status.text = "${model.title}: $pct%"
                } else if (progress.status == "verifying" && !verifying) {
                    verifying = true
                    status.text = "Checking ${model.title}"
                    lifecycleScope.launch(Dispatchers.IO) {
                        val done = downloader.completeIfReady(model)
                        withContext(Dispatchers.Main) {
                            verifying = false
                            if (done.error != null) status.text = done.error
                            else if (done.done) status.text = "${model.title} ready"
                            renderModels()
                        }
                    }
                } else if (progress.error != null) {
                    status.text = progress.error
                }
            }
            renderModels()
            handler.postDelayed(this, 1000)
        }
    }

    private fun renderModels() {
        val list = findViewById<LinearLayout>(R.id.modelList)
        list.removeAllViews()
        val store = CtrlApp.instance.runtime.engines.store
        for (model in ModelCatalog.recommended) {
            val row = TextView(this).apply {
                setTextColor(getColor(R.color.ctrl_text))
                textSize = 15f
                val ready = store.fileFor(model).isFile
                val selected = settings.localModelId == model.id
                text = buildString {
                    append(model.title)
                    append('\n')
                    append(model.note)
                    append('\n')
                    append(if (ready) "Downloaded" else "Not downloaded")
                    if (selected) append(" · selected")
                }
                setPadding(0, 16, 0, 8)
            }
            val button = Button(this).apply {
                text = if (store.fileFor(model).isFile) "Use this model" else "Download"
                setOnClickListener {
                    if (store.fileFor(model).isFile) {
                        settings.localModelId = model.id
                        settings.ggufUri = store.fileFor(model).absolutePath
                        status.text = "Selected ${model.title}"
                        renderModels()
                    } else {
                        downloader.enqueue(model)
                        status.text = "Downloading ${model.title}"
                    }
                }
            }
            list.addView(row)
            list.addView(button)
        }
        val engine = CtrlApp.instance.runtime.engines
        findViewById<TextView>(R.id.localEngine).text =
            "Runtime ${if (engine.llama.available) "loaded in APK" else "missing on this ABI"} · " +
                "Vulkan ${if (engine.vulkanLibraryPresent()) "available" else "CPU only"}"
    }

    private fun benchmark() {
        status.text = "Benchmark running…"
        lifecycleScope.launch {
            val text = withContext(Dispatchers.IO) {
                try {
                    val runtime = CtrlApp.instance.runtime
                    runtime.engines.ensureLoaded(settings)
                    runtime.engines.llama.generate(
                        GenerateRequest(
                            messages = listOf(
                                ChatTurn("system", "Reply with one short sentence."),
                                ChatTurn("user", "Say ready."),
                            ),
                            maxTokens = 32,
                            temperature = 0.1f,
                        ),
                    ) { event ->
                        if (event is GenerateEvent.Failed) throw IllegalStateException(event.message)
                    }
                    runtime.engines.llama.lastStats.ifBlank { "Benchmark finished" }
                } catch (e: Exception) {
                    e.message ?: "Benchmark failed"
                }
            }
            status.text = text
        }
    }

    companion object {
        const val EXTRA_BENCHMARK = "benchmark"
    }
}
