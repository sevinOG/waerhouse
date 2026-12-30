package dev.sevin.ctrl.overlay

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.PixelFormat
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.R
import dev.sevin.ctrl.phone.ChatHeadCatalog
import dev.sevin.ctrl.phone.PhoneApi
import dev.sevin.ctrl.phone.PhoneConfirm
import dev.sevin.ctrl.phone.PhoneRunGate
import dev.sevin.ctrl.phone.PhoneToolPoller
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.math.abs

/**
 * One logo bubble. Tapping it opens a short bar of recent agent heads.
 * One WindowManager, and the chat panel is inflated only while it is open.
 */
class OverlayController(private val context: Context) {
    private val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
    private val handler = Handler(Looper.getMainLooper())
    private var root: View? = null
    private var params: WindowManager.LayoutParams? = null
    private var bar: View? = null
    private var barParams: WindowManager.LayoutParams? = null
    private var panel: View? = null
    private var panelParams: WindowManager.LayoutParams? = null
    private var panelAgent: String = ""
    private var panelChat: String = ""
    private var closeTarget: View? = null
    private var suppressedByMain = false
    private var keepScreenOn = false
    private var panelWasExpanded = false
    private var hiddenForCapture = false
    private val refresh: () -> Unit = { handler.post { render() } }

    val showing: Boolean get() = root != null

    fun setSuppressedByMainActivity(suppressed: Boolean) {
        suppressedByMain = suppressed && !PhoneRunGate.running
        handler.post {
            if (suppressedByMain) hide()
            else if (CtrlApp.instance.runtime.settings.chatHeadVisible) show()
        }
    }

    @SuppressLint("InflateParams")
    fun show() {
        if (root != null || suppressedByMain) return
        if (!Settings.canDrawOverlays(context)) return
        val view = LayoutInflater.from(context).inflate(R.layout.overlay_chat_head, null)
        val lp = overlayParams(false).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(8)
            y = dp(160)
        }
        root = view
        params = lp
        bindBubble(view, lp)
        wm.addView(view, lp)
        applyBubbleSize()
        CtrlApp.instance.runtime.addListener(refresh)
        render()
        Thread {
            ChatHeadCatalog.refresh()
            handler.post { render() }
        }.start()
    }

    fun hide() {
        closePanel()
        closeBar()
        hideCloseTarget()
        val view = root ?: return
        CtrlApp.instance.runtime.removeListener(refresh)
        runCatching { wm.removeView(view) }
        root = null
        params = null
    }

    fun dismissFromUser() {
        CtrlApp.instance.runtime.settings.chatHeadVisible = false
        hide()
    }

    fun expand() = openBar()

    fun collapse() {
        closePanel()
        closeBar()
    }

    fun applyBubbleSize() {
        val view = root ?: return
        val visual = dp(CtrlApp.instance.runtime.settings.chatHeadSizeDp)
        val touch = dp(maxOf(CtrlApp.instance.runtime.settings.chatHeadSizeDp + 14, 48))
        view.findViewById<FrameLayout>(R.id.bubbleHit).layoutParams = FrameLayout.LayoutParams(touch, touch)
        view.findViewById<ImageView>(R.id.bubble).layoutParams = FrameLayout.LayoutParams(visual, visual, Gravity.CENTER)
        view.requestLayout()
        params?.let { runCatching { wm.updateViewLayout(view, it) } }
    }

    fun setKeepScreenOn(enabled: Boolean) {
        keepScreenOn = enabled
    }

    fun setAgentMode(enabled: Boolean) {
        handler.post { render() }
    }

    fun noteRun(agentId: String) {
        handler.post { render() }
    }

    fun showConfirm(reason: String) {
        handler.post {
            if (root == null) show()
            if (panel == null) {
                val id = PhoneRunGate.agentId.ifBlank { ChatHeadCatalog.heads.firstOrNull()?.id.orEmpty() }
                if (id.isNotBlank()) openPanel(id)
            }
            panel?.findViewById<View>(R.id.confirmBar)?.visibility = View.VISIBLE
            panel?.findViewById<TextView>(R.id.confirmText)?.text = reason
        }
    }

    fun hideConfirm() {
        handler.post { panel?.findViewById<View>(R.id.confirmBar)?.visibility = View.GONE }
    }

    fun collapseIfCovering(x: Int, y: Int): Boolean {
        val rect = coveringBounds() ?: return false
        if (!OverlayHit.covers(rect, x, y)) return false
        return collapseForGesture()
    }

    fun collapseIfCoveringSegment(x1: Int, y1: Int, x2: Int, y2: Int): Boolean {
        val rect = coveringBounds() ?: return false
        if (!OverlayHit.segmentHits(rect, x1, y1, x2, y2)) return false
        return collapseForGesture()
    }

    fun restoreAfterGesture() {
        if (!panelWasExpanded) return
        panelWasExpanded = false
        val id = panelAgent
        if (id.isNotBlank()) handler.post { openPanel(id) }
    }

    fun hideForCapture() {
        runOnMainSync {
            hiddenForCapture = true
            root?.visibility = View.INVISIBLE
            bar?.visibility = View.INVISIBLE
            panel?.visibility = View.INVISIBLE
        }
        try {
            Thread.sleep(16)
        } catch (_: InterruptedException) {
        }
    }

    fun restoreAfterCapture() {
        runOnMainSync {
            if (!hiddenForCapture) return@runOnMainSync
            hiddenForCapture = false
            root?.visibility = View.VISIBLE
            bar?.visibility = View.VISIBLE
            panel?.visibility = View.VISIBLE
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun bindBubble(view: View, lp: WindowManager.LayoutParams) {
        val bubble = view.findViewById<View>(R.id.bubbleHit)
        var downX = 0f
        var downY = 0f
        var startX = 0
        var startY = 0
        var dragged = false
        bubble.setOnTouchListener { _, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    downX = event.rawX
                    downY = event.rawY
                    startX = lp.x
                    startY = lp.y
                    dragged = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - downX).toInt()
                    val dy = (event.rawY - downY).toInt()
                    if (abs(dx) + abs(dy) > dp(6)) {
                        if (!dragged) showCloseTarget()
                        dragged = true
                    }
                    if (dragged) {
                        lp.x = startX + dx
                        lp.y = startY + dy
                        runCatching { wm.updateViewLayout(view, lp) }
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    hideCloseTarget()
                    if (!dragged) {
                        if (bar == null) openBar() else closeBar()
                    } else if (overClose(lp) || flung(lp, event.rawX - downX)) {
                        dismissFromUser()
                    } else {
                        snap()
                    }
                    true
                }
                else -> false
            }
        }
    }

    @SuppressLint("InflateParams", "ClickableViewAccessibility")
    private fun openBar() {
        if (bar != null || root == null) return
        val view = LayoutInflater.from(context).inflate(R.layout.overlay_agent_bar, null)
        val bubble = params ?: return
        val lp = overlayParams(false).apply {
            gravity = Gravity.TOP or Gravity.START
            flags = flags or WindowManager.LayoutParams.FLAG_WATCH_OUTSIDE_TOUCH
            x = bubble.x + bubbleTouch()
            y = bubble.y
        }
        view.setOnTouchListener { _, event ->
            if (event.actionMasked == MotionEvent.ACTION_OUTSIDE) {
                closeBar()
                true
            } else false
        }
        view.findViewById<Button>(R.id.btnBarStop).setOnClickListener { PhoneToolPoller.requestStop() }
        bar = view
        barParams = lp
        wm.addView(view, lp)
        Thread {
            ChatHeadCatalog.refresh()
            handler.post { fillBar(ChatHeadCatalog.heads) }
        }.start()
    }

    @SuppressLint("InflateParams")
    private fun fillBar(agents: List<dev.sevin.ctrl.phone.HeadAgent>) {
        val view = bar ?: return
        val row = view.findViewById<LinearLayout>(R.id.agentRow)
        row.removeAllViews()
        agents.forEach { agent ->
            val head = LayoutInflater.from(context).inflate(R.layout.overlay_agent_head, row, false)
            val image = head.findViewById<ImageView>(R.id.headAvatar)
            image.contentDescription = agent.name
            ChatAvatars.show(image, agent.id, agent.avatarUrl)
            val running = PhoneRunGate.running && PhoneRunGate.agentId == agent.id
            head.findViewById<View>(R.id.headRing).visibility = if (running) View.VISIBLE else View.GONE
            head.setOnClickListener { openPanel(agent.id) }
            row.addView(head)
        }
        val running = PhoneRunGate.running
        view.findViewById<View>(R.id.btnBarStop).visibility = if (running) View.VISIBLE else View.GONE
    }

    private fun closeBar() {
        val view = bar ?: return
        runCatching { wm.removeView(view) }
        bar = null
        barParams = null
    }

    @SuppressLint("InflateParams")
    private fun openPanel(agentId: String) {
        closePanel()
        val agent = ChatHeadCatalog.find(agentId)
        val view = LayoutInflater.from(context).inflate(R.layout.overlay_agent_panel, null)
        val lp = overlayParams(true).apply {
            gravity = Gravity.TOP or Gravity.START
            x = dp(12)
            y = dp(120)
        }
        view.findViewById<TextView>(R.id.panelTitle).text = agent?.name ?: "Chat"
        view.findViewById<Button>(R.id.btnCollapse).setOnClickListener { closePanel() }
        view.findViewById<Button>(R.id.btnStop).setOnClickListener { PhoneToolPoller.requestStop() }
        view.findViewById<Button>(R.id.btnConfirm).setOnClickListener {
            PhoneConfirm.resolve(true)
            CtrlApp.instance.runtime.agent.resolveConfirm(true)
        }
        view.findViewById<Button>(R.id.btnDeny).setOnClickListener {
            PhoneConfirm.resolve(false)
            CtrlApp.instance.runtime.agent.resolveConfirm(false)
        }
        val input = view.findViewById<EditText>(R.id.overlayInput)
        val send = {
            val text = input.text.toString().trim()
            if (text.isNotEmpty()) {
                input.setText("")
                sendMessage(agentId, text)
            }
        }
        view.findViewById<Button>(R.id.btnSend).setOnClickListener { send() }
        input.setOnEditorActionListener { _, actionId, _ ->
            if (actionId == EditorInfo.IME_ACTION_SEND) {
                send(); true
            } else false
        }
        panel = view
        panelParams = lp
        panelAgent = agentId
        panelChat = ""
        wm.addView(view, lp)
        loadPanel(agentId)
    }

    private fun sendMessage(agentId: String, text: String) {
        if (PhoneRunGate.running && PhoneRunGate.agentId != agentId) {
            showConfirm("Another agent is controlling the phone. Stop that run?")
            Thread {
                val ok = PhoneConfirm.ask()
                hideConfirm()
                if (!ok) return@Thread
                PhoneToolPoller.requestStop()
                postSend(agentId, text)
            }.start()
            return
        }
        postSend(agentId, text)
    }

    private fun postSend(agentId: String, text: String) {
        Thread {
            val chat = panelChat.ifBlank { PhoneApi.dmFor(agentId) }
            panelChat = chat
            if (chat.isNotBlank()) PhoneApi.send(chat, text)
            handler.post { loadPanel(agentId) }
        }.start()
    }

    private fun loadPanel(agentId: String) {
        Thread {
            val chat = panelChat.ifBlank { PhoneApi.dmFor(agentId) }
            panelChat = chat
            val text = if (chat.isBlank()) "Pair this phone to chat." else PhoneApi.messages(chat)
            handler.post {
                val view = panel ?: return@post
                if (panelAgent != agentId) return@post
                view.findViewById<TextView>(R.id.chatText).text = text.ifBlank { "No messages yet." }
                view.findViewById<ScrollView>(R.id.chatScroll).fullScroll(View.FOCUS_DOWN)
                render()
            }
        }.start()
    }

    private fun closePanel() {
        val view = panel ?: return
        runCatching { wm.removeView(view) }
        panel = null
        panelParams = null
    }

    private fun render() {
        val view = root ?: return
        val running = PhoneRunGate.running
        view.findViewById<View>(R.id.runRing).visibility = if (running) View.VISIBLE else View.GONE
        val badge = view.findViewById<ImageView>(R.id.runBadge)
        if (running) {
            badge.visibility = View.VISIBLE
            val agent = ChatHeadCatalog.find(PhoneRunGate.agentId)
            ChatAvatars.show(badge, PhoneRunGate.agentId, agent?.avatarUrl)
        } else {
            badge.visibility = View.GONE
        }
        bar?.let { fillBar(ChatHeadCatalog.heads) }
        panel?.findViewById<TextView>(R.id.progress)?.text =
            if (running && PhoneRunGate.agentId == panelAgent) PhoneRunGate.progress.ifBlank { "Working" } else ""
    }

    private fun snap() {
        val lp = params ?: return
        val view = root ?: return
        val screen = screenSize()
        lp.x = OverlayGestures.nearestSideX(lp.x, bubbleTouch(), screen.first, dp(8))
        lp.y = OverlayGestures.clampY(lp.y, bubbleTouch(), screen.second, dp(8))
        runCatching { wm.updateViewLayout(view, lp) }
    }

    private fun overClose(lp: WindowManager.LayoutParams): Boolean {
        val screen = screenSize()
        return OverlayGestures.inRadius(
            lp.x + bubbleTouch() / 2f,
            lp.y + bubbleTouch() / 2f,
            screen.first / 2f,
            screen.second - dp(72).toFloat(),
            dp(56).toFloat(),
        )
    }

    private fun flung(lp: WindowManager.LayoutParams, dx: Float): Boolean {
        val screen = screenSize()
        return OverlayGestures.flungOffEdge(lp.x, bubbleTouch(), screen.first, dx * 8f)
    }

    @SuppressLint("InflateParams")
    private fun showCloseTarget() {
        if (closeTarget != null) return
        val view = LayoutInflater.from(context).inflate(R.layout.overlay_close_target, null)
        val lp = overlayParams(false).apply {
            gravity = Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL
            y = dp(24)
        }
        closeTarget = view
        runCatching { wm.addView(view, lp) }
    }

    private fun hideCloseTarget() {
        val view = closeTarget ?: return
        runCatching { wm.removeView(view) }
        closeTarget = null
    }

    private fun collapseForGesture(): Boolean {
        if (panel == null && bar == null) return false
        panelWasExpanded = panel != null
        runOnMainSync {
            closePanel()
            closeBar()
        }
        return true
    }

    private fun coveringBounds(): OverlayRect? {
        val view = panel ?: bar ?: return null
        val lp = panelParams ?: barParams ?: return null
        val width = view.width.takeIf { it > 0 } ?: dp(260)
        val height = view.height.takeIf { it > 0 } ?: dp(56)
        return OverlayRect(lp.x, lp.y, lp.x + width, lp.y + height)
    }

    private fun runOnMainSync(block: () -> Unit) {
        if (Looper.myLooper() == Looper.getMainLooper()) {
            block()
            return
        }
        val latch = CountDownLatch(1)
        handler.post {
            try {
                block()
            } finally {
                latch.countDown()
            }
        }
        latch.await(500, TimeUnit.MILLISECONDS)
    }

    private fun overlayParams(focusable: Boolean): WindowManager.LayoutParams {
        val type = if (Build.VERSION.SDK_INT >= 26) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }
        return WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            type,
            overlayFlags(focusable),
            PixelFormat.TRANSLUCENT,
        )
    }

    private fun overlayFlags(focusable: Boolean): Int {
        var base = WindowManager.LayoutParams.FLAG_NOT_TOUCH_MODAL
        if (keepScreenOn) base = base or WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
        return if (focusable) base else base or WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE
    }

    private fun screenSize(): Pair<Int, Int> {
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        wm.defaultDisplay.getRealMetrics(metrics)
        return metrics.widthPixels to metrics.heightPixels
    }

    private fun bubbleTouch(): Int =
        dp(maxOf(CtrlApp.instance.runtime.settings.chatHeadSizeDp + 14, 48))

    private fun dp(value: Int): Int =
        (value * context.resources.displayMetrics.density).toInt()
}
