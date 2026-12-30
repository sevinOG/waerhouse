package dev.sevin.ctrl.ui

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.ScrollView
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import dev.sevin.ctrl.ChatMessage
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.a11y.CtrlAccessibilityService
import dev.sevin.ctrl.safety.CrashReporter
import dev.sevin.ctrl.service.CtrlForegroundService

class MainActivity : AppCompatActivity() {
    private lateinit var adapter: ChatAdapter
    private val refresh = { runOnUiThread { render() } }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.ctrl_main)
        adapter = ChatAdapter()
        val list = findViewById<RecyclerView>(R.id.chatList)
        list.layoutManager = LinearLayoutManager(this).apply { stackFromEnd = true }
        list.adapter = adapter

        findViewById<Button>(R.id.btnSettings).setOnClickListener {
            startActivity(Intent(this, SettingsActivity::class.java))
        }
        findViewById<Button>(R.id.btnLog).setOnClickListener {
            startActivity(Intent(this, ActionLogActivity::class.java))
        }
        findViewById<Switch>(R.id.switchChatHead).setOnCheckedChangeListener { _, checked ->
            setChatHeadVisible(checked)
        }
        findViewById<Button>(R.id.btnStop).setOnClickListener {
            CtrlApp.instance.runtime.agent.stop("stopped: user", "stopped: user")
        }
        findViewById<Button>(R.id.btnContinue).setOnClickListener {
            CtrlApp.instance.runtime.agent.continueRun()
        }
        findViewById<Button>(R.id.btnClearChat).setOnClickListener {
            CtrlApp.instance.runtime.clearChat()
        }
        findViewById<Button>(R.id.btnCrashView).setOnClickListener { viewCrash() }
        findViewById<Button>(R.id.btnCrashCopy).setOnClickListener { copyCrash() }
        findViewById<Button>(R.id.btnCrashShare).setOnClickListener { shareCrash() }
        val input = findViewById<EditText>(R.id.input)
        val send = {
            val text = input.text.toString()
            input.setText("")
            CtrlApp.instance.runtime.agent.submit(text)
        }
        findViewById<Button>(R.id.btnSend).setOnClickListener { send() }
        input.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                send(); true
            } else false
        }
        handleIntent(intent)
        bindCrashBanner()
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    override fun onStart() {
        super.onStart()
        CtrlApp.instance.runtime.addListener(refresh)
        render()
        bindCrashBanner()
    }

    override fun onResume() {
        super.onResume()
        CtrlApp.instance.runtime.attachMainActivity(this)
        render()
    }

    override fun onPause() {
        CtrlApp.instance.runtime.detachMainActivity(this)
        super.onPause()
    }

    override fun onStop() {
        CtrlApp.instance.runtime.removeListener(refresh)
        super.onStop()
    }

    private fun handleIntent(intent: Intent?) {
        if (intent?.getBooleanExtra(EXTRA_EXPAND, false) == true) {
            CtrlApp.instance.runtime.overlay.expand()
        }
    }

    private fun setChatHeadVisible(visible: Boolean) {
        val runtime = CtrlApp.instance.runtime
        if (visible) {
            if (!Settings.canDrawOverlays(this)) {
                findViewById<Switch>(R.id.switchChatHead).isChecked = false
                startActivity(Intent(this, OnboardingActivity::class.java))
                return
            }
            runtime.settings.chatHeadVisible = true
            CtrlForegroundService.start(this, CtrlForegroundService.ACTION_SHOW_HEAD)
        } else if (runtime.overlay.showing) {
            runtime.overlay.dismissFromUser()
        } else {
            runtime.settings.chatHeadVisible = false
        }
    }

    private fun bindCrashBanner() {
        val crash = CrashReporter.readLastCrash(this)
        val interrupted = CtrlApp.instance.runtime.lastRunInterrupted
        val banner = findViewById<View>(R.id.crashBanner)
        if (crash == null && !interrupted) {
            banner.visibility = View.GONE
            return
        }
        banner.visibility = View.VISIBLE
        val text = buildString {
            if (interrupted) append("Last run was interrupted (crash)")
            if (crash != null) {
                if (isNotEmpty()) append(". ")
                append("A crash report is available.")
            }
        }
        findViewById<TextView>(R.id.crashBannerText).text = text
    }

    private fun crashPayload(): String {
        val crash = CrashReporter.readLastCrash(this)
        val interrupted = if (CtrlApp.instance.runtime.lastRunInterrupted) {
            "Last run was interrupted (crash)\n\n"
        } else {
            ""
        }
        return interrupted + (crash ?: CrashReporter.debugLog(this))
    }

    private fun viewCrash() {
        val body = crashPayload()
        val scroll = ScrollView(this)
        val text = TextView(this).apply {
            setPadding(32, 24, 32, 24)
            setTextIsSelectable(true)
            this.text = body
        }
        scroll.addView(text)
        AlertDialog.Builder(this)
            .setTitle("Crash report")
            .setView(scroll)
            .setPositiveButton("Close", null)
            .show()
    }

    private fun copyCrash() {
        val clipboard = getSystemService(CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("CTRL crash", crashPayload()))
        Toast.makeText(this, "Crash report copied", Toast.LENGTH_SHORT).show()
    }

    private fun shareCrash() {
        val send = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, "CTRL crash report")
            putExtra(Intent.EXTRA_TEXT, crashPayload())
        }
        startActivity(Intent.createChooser(send, "Share crash report"))
    }

    private fun render() {
        val runtime = CtrlApp.instance.runtime
        adapter.submit(runtime.messages.toList())
        val a11y = if (CtrlAccessibilityService.instance != null) "accessibility on" else "accessibility off"
        val overlay = if (runtime.settings.chatHeadVisible) "overlay on" else "overlay off"
        val provider = runtime.settings.selectedProvider.displayName
        findViewById<TextView>(R.id.statusText).text = dev.sevin.ctrl.agent.StatusLine.render(
            runtime.progress,
            provider,
            a11y,
            overlay,
            runtime.settings.autoApproveActions,
        )
        val toggle = findViewById<Switch>(R.id.switchChatHead)
        if (toggle.isChecked != runtime.settings.chatHeadVisible) {
            toggle.setOnCheckedChangeListener(null)
            toggle.isChecked = runtime.settings.chatHeadVisible
            toggle.setOnCheckedChangeListener { _, checked -> setChatHeadVisible(checked) }
        }
        findViewById<Button>(R.id.btnContinue).visibility =
            if (runtime.agent.canContinue) View.VISIBLE else View.GONE
        findViewById<RecyclerView>(R.id.chatList).scrollToPosition((adapter.itemCount - 1).coerceAtLeast(0))
        bindCrashBanner()
    }

    companion object {
        const val EXTRA_EXPAND = "expand"
    }
}

private class ChatAdapter : RecyclerView.Adapter<ChatAdapter.Holder>() {
    private val items = mutableListOf<ChatMessage>()

    fun submit(next: List<ChatMessage>) {
        items.clear()
        items.addAll(next)
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
        val view = LayoutInflater.from(parent.context).inflate(R.layout.item_chat, parent, false)
        return Holder(view)
    }

    override fun getItemCount(): Int = items.size

    override fun onBindViewHolder(holder: Holder, position: Int) {
        val item = items[position]
        holder.bubble.text = "${item.role}: ${item.text}"
        holder.bubble.setBackgroundResource(
            if (item.role == "user") R.drawable.bg_bubble_user else R.drawable.bg_bubble_assistant,
        )
    }

    class Holder(view: View) : RecyclerView.ViewHolder(view) {
        val bubble: TextView = view.findViewById(R.id.bubble)
    }
}
