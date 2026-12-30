package dev.sevin.ctrl.ui

import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.inference.ChatTurn
import dev.sevin.ctrl.inference.GenerateEvent
import dev.sevin.ctrl.inference.GenerateRequest
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

/** On-device chat used when the Waerhouse PC is unreachable. */
class LocalChatActivity : AppCompatActivity() {
    private val history = mutableListOf<ChatTurn>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_local_chat)
        val transcript = findViewById<TextView>(R.id.localTranscript)
        val input = findViewById<EditText>(R.id.localInput)
        findViewById<Button>(R.id.btnLocalSend).setOnClickListener {
            val text = input.text.toString().trim()
            if (text.isEmpty()) return@setOnClickListener
            input.setText("")
            history += ChatTurn("user", text)
            transcript.append("\nYou: $text\n")
            transcript.append("Local: ")
            lifecycleScope.launch {
                var streamed = false
                val reply = withContext(Dispatchers.IO) {
                    generate { piece ->
                        streamed = true
                        runOnUiThread { transcript.append(piece) }
                    }
                }
                val body = reply.substringBefore("\nprompt_tokens=").trim()
                history += ChatTurn("assistant", body)
                if (!streamed && body.isNotBlank()) transcript.append(body)
                transcript.append("\n")
                val stats = reply.substringAfter("\nprompt_tokens=", "")
                if (stats.isNotBlank()) transcript.append("prompt_tokens=$stats\n")
            }
        }
    }

    private suspend fun generate(onToken: (String) -> Unit): String {
        val runtime = CtrlApp.instance.runtime
        return try {
            runtime.engines.holdWarm = true
            runtime.engines.ensureLoaded(runtime.settings)
            val out = StringBuilder()
            val messages = mutableListOf(ChatTurn("system", "You are Waerhouse on this phone. Answer briefly."))
            messages += history.takeLast(8)
            runtime.engines.llama.generate(
                GenerateRequest(messages, maxTokens = 256, temperature = 0.4f),
            ) { event ->
                when (event) {
                    is GenerateEvent.Token -> {
                        out.append(event.text)
                        onToken(event.text)
                    }
                    is GenerateEvent.Completed -> if (out.isEmpty()) out.append(event.text)
                    is GenerateEvent.Failed -> throw IllegalStateException(event.message)
                }
            }
            val stats = runtime.engines.llama.lastStats
            if (stats.isBlank()) out.toString().trim() else out.toString().trim() + "\n" + stats
        } catch (e: Exception) {
            e.message ?: "Local model failed"
        } finally {
            runtime.engines.holdWarm = false
            runtime.engines.touch()
        }
    }
}
