package dev.sevin.waerhouse

import android.Manifest
import android.app.DownloadManager
import android.content.ClipData
import android.content.Intent
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.view.View
import android.view.Window
import android.view.WindowManager
import android.webkit.CookieManager
import android.webkit.URLUtil
import android.webkit.ValueCallback
import android.net.http.SslError
import android.webkit.SslErrorHandler
import android.webkit.WebChromeClient
import android.webkit.WebResourceError
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebSettings
import android.webkit.WebView
import android.webkit.WebViewClient
import android.widget.ProgressBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.OnBackPressedCallback
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.core.content.FileProvider
import androidx.core.graphics.Insets
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsAnimationCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.button.MaterialButton
import com.google.android.material.textfield.TextInputEditText
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.inference.FallbackMode
import dev.sevin.ctrl.inference.FallbackSwitcher
import dev.sevin.ctrl.inference.ServerHealth
import dev.sevin.ctrl.ui.LocalChatActivity
import dev.sevin.ctrl.ui.LocalModelActivity
import dev.sevin.ctrl.HostBridge
import dev.sevin.ctrl.phone.PhoneApi
import dev.sevin.ctrl.phone.PhoneToolPoller
import dev.sevin.ctrl.service.CtrlForegroundService
import dev.sevin.ctrl.ui.SettingsActivity
import java.io.ByteArrayInputStream
import java.io.File
import java.util.concurrent.Executors

class MainActivity : AppCompatActivity() {
    private enum class Screen { SETUP, WEB, STATUS }

    private lateinit var store: ServerStore
    private lateinit var setupGroup: View
    private lateinit var webView: WebView
    private lateinit var statusGroup: View
    private lateinit var statusProgress: ProgressBar
    private lateinit var statusTitle: TextView
    private lateinit var statusBody: TextView
    private lateinit var statusRetry: MaterialButton
    private lateinit var statusChangeServer: MaterialButton
    private lateinit var serverUrl: TextInputEditText
    private lateinit var testStatus: TextView
    private lateinit var statusSettings: MaterialButton
    private lateinit var localChip: MaterialButton

    private val io = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())
    private var generation = 0
    private var screen = Screen.SETUP
    private var screenBeforeSetup = Screen.SETUP
    private var pageFailed = false
    private var clearHistoryOnNextFinish = false
    private var fileCallback: ValueCallback<Array<Uri>>? = null
    private var cameraCapture: Uri? = null
    private var cameraFile: File? = null
    private var webLoadedOnce = false

    private val allowLocalTestHosts: Boolean
        get() = (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE) != 0

    private val fileChooser = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult(),
    ) { result ->
        val callback = fileCallback
        fileCallback = null
        if (callback == null) {
            discardCapture()
            return@registerForActivityResult
        }
        if (result.resultCode != RESULT_OK) {
            discardCapture()
            callback.onReceiveValue(null)
            return@registerForActivityResult
        }
        val uris = chosenUris(result.data)
        val captured = takeCaptureIfWritten()
        if (uris.isEmpty() && captured != null) uris.add(captured)
        callback.onReceiveValue(if (uris.isEmpty()) null else uris.toTypedArray())
    }

    private val pageTimeout = Runnable {
        if (screen == Screen.WEB && !pageFailed) {
            pageFailed = true
            showStatus(
                title = getString(R.string.error_title),
                body = getString(R.string.error_body),
                showActions = true,
            )
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        supportRequestWindowFeature(Window.FEATURE_NO_TITLE)
        super.onCreate(savedInstanceState)
        applyWindowChrome()
        // Android 12+ keeps a splash window until its exit animation ends. On a
        // headless emulator that window never hands focus to this activity.
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            splashScreen.setOnExitAnimationListener { splash -> splash.remove() }
        }
        if (allowLocalTestHosts) {
            WebView.setWebContentsDebuggingEnabled(true)
        }
        store = ServerStore(this)
        setContentView(R.layout.activity_main)
        bindViews()
        installInsets()
        hideStatusBar()
        configureWebView()
        wireClicks()
        if (!CtrlApp.installed) CtrlApp.install(this)
        if (CtrlApp.instance.runtime.settings.chatHeadVisible &&
            android.provider.Settings.canDrawOverlays(this)
        ) {
            CtrlForegroundService.start(this, CtrlForegroundService.ACTION_SHOW_HEAD)
        }
        onBackPressedDispatcher.addCallback(this, object : OnBackPressedCallback(true) {
            override fun handleOnBackPressed() {
                handleBack()
            }
        })

        if (savedInstanceState != null) {
            restore(savedInstanceState)
        } else {
            val saved = store.get()
            if (saved != null) {
                beginOpen(saved)
            } else {
                showSetup(ServerUrlPolicy.DEFAULT_URL)
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString(STATE_FIELD, serverUrl.text?.toString().orEmpty())
        outState.putString(STATE_SCREEN, screen.name)
        outState.putString(STATE_TITLE, statusTitle.text?.toString().orEmpty())
        outState.putString(STATE_BODY, statusBody.text?.toString().orEmpty())
        outState.putBoolean(STATE_ACTIONS, statusRetry.visibility == View.VISIBLE)
        webView.saveState(outState)
    }

    override fun onPause() {
        webView.onPause()
        if (CtrlApp.installed) {
            CtrlApp.instance.runtime.overlay.setSuppressedByMainActivity(false)
        }
        super.onPause()
    }

    override fun onResume() {
        super.onResume()
        @Suppress("DEPRECATION")
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
        hideStatusBar()
        webView.onResume()
        refreshLocalChip()
        if (CtrlApp.installed) {
            CtrlApp.instance.runtime.overlay.setSuppressedByMainActivity(true)
        }
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) hideStatusBar()
    }

    override fun onDestroy() {
        generation += 1
        mainHandler.removeCallbacks(pageTimeout)
        fileCallback?.onReceiveValue(null)
        fileCallback = null
        discardCapture()
        io.shutdownNow()
        if (this::webView.isInitialized) {
            webView.stopLoading()
        }
        super.onDestroy()
    }

    @Suppress("DEPRECATION")
    private fun applyWindowChrome() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1) {
            val attrs = window.attributes
            attrs.layoutInDisplayCutoutMode =
                WindowManager.LayoutParams.LAYOUT_IN_DISPLAY_CUTOUT_MODE_SHORT_EDGES
            window.attributes = attrs
        }
        val background = getColor(R.color.bg)
        window.statusBarColor = background
        window.navigationBarColor = background
        window.decorView.setBackgroundColor(background)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            window.isStatusBarContrastEnforced = false
            window.isNavigationBarContrastEnforced = false
        }
        WindowCompat.setDecorFitsSystemWindows(window, false)
        // Edge-to-edge ignores this flag. It stays set so older releases still
        // resize, and the inset listener below does the resize when the flag does not.
        @Suppress("DEPRECATION")
        window.setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_ADJUST_RESIZE)
    }

    private fun hideStatusBar() {
        val controller = WindowCompat.getInsetsController(window, window.decorView)
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        controller.isAppearanceLightStatusBars = false
        controller.isAppearanceLightNavigationBars = false
        // Navigation and gesture bars stay visible. Only the status bar hides,
        // and Android clears that hide when a dialog or the keyboard returns.
        controller.hide(WindowInsetsCompat.Type.statusBars())
        findViewById<View>(R.id.root)?.let { ViewCompat.requestApplyInsets(it) }
    }

    private fun installInsets() {
        val root = findViewById<View>(R.id.root)
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, insets ->
            applyShellPadding(view, insets)
            // The root padding already shrunk the WebView by the keyboard height.
            // Hand the insets back as zero so the page does not add that gap again.
            WindowInsetsCompat.Builder(insets)
                .setInsets(WindowInsetsCompat.Type.systemBars(), Insets.NONE)
                .setInsets(WindowInsetsCompat.Type.displayCutout(), Insets.NONE)
                .setInsets(WindowInsetsCompat.Type.ime(), Insets.NONE)
                .build()
        }
        ViewCompat.setWindowInsetsAnimationCallback(
            root,
            object : WindowInsetsAnimationCompat.Callback(WindowInsetsAnimationCompat.Callback.DISPATCH_MODE_STOP) {
                override fun onProgress(
                    insets: WindowInsetsCompat,
                    runningAnimations: List<WindowInsetsAnimationCompat>,
                ): WindowInsetsCompat {
                    applyShellPadding(root, insets)
                    return insets
                }
            },
        )
        ViewCompat.requestApplyInsets(root)
    }

    private fun applyShellPadding(view: View, insets: WindowInsetsCompat) {
        val cutout = insets.getInsets(WindowInsetsCompat.Type.displayCutout())
        val nav = insets.getInsets(WindowInsetsCompat.Type.navigationBars())
        val status = insets.getInsets(WindowInsetsCompat.Type.statusBars())
        val ime = insets.getInsets(WindowInsetsCompat.Type.ime())
        val padding = shellContentPadding(
            cutoutLeft = cutout.left,
            cutoutTop = cutout.top,
            cutoutRight = cutout.right,
            cutoutBottom = cutout.bottom,
            navLeft = nav.left,
            navRight = nav.right,
            navBottom = nav.bottom,
            imeVisible = insets.isVisible(WindowInsetsCompat.Type.ime()),
            imeBottom = ime.bottom,
            statusTop = status.top,
            statusVisible = insets.isVisible(WindowInsetsCompat.Type.statusBars()),
        )
        view.setPadding(padding.left, padding.top, padding.right, padding.bottom)
    }

    private fun bindViews() {
        setupGroup = findViewById(R.id.setup_group)
        webView = findViewById(R.id.webview)
        statusGroup = findViewById(R.id.status_group)
        statusProgress = findViewById(R.id.status_progress)
        statusTitle = findViewById(R.id.status_title)
        statusBody = findViewById(R.id.status_body)
        statusRetry = findViewById(R.id.status_retry)
        statusChangeServer = findViewById(R.id.status_change_server)
        serverUrl = findViewById(R.id.server_url)
        testStatus = findViewById(R.id.test_status)
        statusSettings = findViewById(R.id.status_settings)
        localChip = findViewById(R.id.local_chip)
    }

    private fun wireClicks() {
        findViewById<MaterialButton>(R.id.test_connection).setOnClickListener { testConnection() }
        findViewById<MaterialButton>(R.id.save_open).setOnClickListener { saveAndOpen() }
        findViewById<MaterialButton>(R.id.settings).setOnClickListener { openSettings() }
        findViewById<MaterialButton>(R.id.local_model).setOnClickListener { openLocalModel() }
        localChip.setOnClickListener { openLocalChat() }
        statusSettings.setOnClickListener { openSettings() }
        statusRetry.setOnClickListener {
            val origin = store.get() ?: normalizedField() ?: return@setOnClickListener
            beginOpen(origin)
        }
        statusChangeServer.setOnClickListener { openChangeServer() }
        serverUrl.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) = Unit
            override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                if (testStatus.text.isNotEmpty() && screen == Screen.SETUP) {
                    testStatus.text = ""
                }
            }
        })
    }

    private fun configureWebView() {
        webView.setBackgroundColor(getColor(R.color.bg))
        val settings = webView.settings
        settings.javaScriptEnabled = true
        settings.domStorageEnabled = true
        settings.loadsImagesAutomatically = true
        settings.useWideViewPort = true
        settings.loadWithOverviewMode = true
        settings.mediaPlaybackRequiresUserGesture = false
        settings.allowFileAccess = false
        settings.allowContentAccess = true
        settings.javaScriptCanOpenWindowsAutomatically = false
        settings.setSupportMultipleWindows(false)
        settings.mixedContentMode = WebSettings.MIXED_CONTENT_NEVER_ALLOW
        settings.cacheMode = WebSettings.LOAD_DEFAULT
        settings.safeBrowsingEnabled = false
        val version = try {
            packageManager.getPackageInfo(packageName, 0).versionName
        } catch (_: Exception) {
            "0"
        }
        settings.userAgentString = settings.userAgentString + " WaerhouseAndroid/" + version
        webView.addJavascriptInterface(ShellBridge(), "WaerhouseShell")

        val cookies = CookieManager.getInstance()
        cookies.setAcceptCookie(true)
        cookies.setAcceptThirdPartyCookies(webView, true)

        webView.webViewClient = object : WebViewClient() {
            override fun shouldOverrideUrlLoading(view: WebView, request: WebResourceRequest): Boolean {
                val uri = request.url ?: return true
                val url = uri.toString()
                if (ServerUrlPolicy.navigationAllowed(url, allowLocalTestHosts)) return false
                val scheme = uri.scheme?.lowercase()
                if (!request.isForMainFrame && (scheme == "https" || scheme == "wss")) return false
                if (request.isForMainFrame && scheme == "https") {
                    try {
                        startActivity(Intent(Intent.ACTION_VIEW, uri))
                    } catch (_: Exception) {
                    }
                }
                return true
            }

            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? {
                val uri = request.url ?: return blockedResponse()
                val scheme = uri.scheme?.lowercase() ?: return blockedResponse()
                if (scheme == "https" || scheme == "wss" || scheme == "data" || scheme == "blob" || scheme == "about") {
                    return null
                }
                if ((scheme == "http" || scheme == "ws") &&
                    ServerUrlPolicy.navigationAllowed(uri.toString(), allowLocalTestHosts)
                ) {
                    return null
                }
                return blockedResponse()
            }

            override fun onPageStarted(view: WebView?, url: String?, favicon: Bitmap?) {
                pageFailed = false
                armPageTimeout()
            }

            override fun onPageFinished(view: WebView?, url: String?) {
                mainHandler.removeCallbacks(pageTimeout)
                if (clearHistoryOnNextFinish) {
                    clearHistoryOnNextFinish = false
                    view?.clearHistory()
                }
                if (!pageFailed && screen == Screen.WEB) {
                    webLoadedOnce = true
                    capturePairingToken()
                    noteOpenChat()
                    PhoneToolPoller.start()
                }
            }

            override fun onReceivedSslError(view: WebView, handler: SslErrorHandler, error: SslError) {
                handler.cancel()
                if (view.url != null && error.url != view.url) return
                pageFailed = true
                mainHandler.removeCallbacks(pageTimeout)
                showStatus(
                    title = getString(R.string.error_title),
                    body = getString(R.string.error_body),
                    showActions = true,
                )
            }

            override fun onReceivedError(view: WebView, request: WebResourceRequest, error: WebResourceError) {
                if (!request.isForMainFrame) return
                pageFailed = true
                mainHandler.removeCallbacks(pageTimeout)
                showStatus(
                    title = getString(R.string.error_title),
                    body = getString(R.string.error_body),
                    showActions = true,
                )
            }

            override fun onReceivedHttpError(
                view: WebView,
                request: WebResourceRequest,
                errorResponse: WebResourceResponse,
            ) {
                if (!request.isForMainFrame || errorResponse.statusCode < 400) return
                pageFailed = true
                mainHandler.removeCallbacks(pageTimeout)
                showStatus(
                    title = getString(R.string.error_title),
                    body = getString(R.string.error_body),
                    showActions = true,
                )
            }
        }

        webView.webChromeClient = object : WebChromeClient() {
            override fun onShowFileChooser(
                view: WebView?,
                filePathCallback: ValueCallback<Array<Uri>>?,
                fileChooserParams: FileChooserParams?,
            ): Boolean {
                fileCallback?.onReceiveValue(null)
                fileCallback = filePathCallback
                discardCapture()
                val intent = fileChooserIntent(fileChooserParams)
                return try {
                    fileChooser.launch(intent)
                    true
                } catch (_: Exception) {
                    fileCallback = null
                    discardCapture()
                    filePathCallback?.onReceiveValue(null)
                    false
                }
            }
        }

        webView.setDownloadListener { url, userAgent, contentDisposition, mimeType, _ ->
            enqueueDownload(url, userAgent, contentDisposition, mimeType)
        }
    }

    private fun testConnection() {
        val origin = normalizedField()
        if (origin == null) {
            testStatus.setTextColor(getColor(R.color.danger_text))
            testStatus.text = getString(R.string.bad_url)
            return
        }
        val gen = ++generation
        testStatus.setTextColor(getColor(R.color.text_muted))
        testStatus.text = getString(R.string.checking)
        io.execute {
            val health = HttpPageFetcher(allowLocalTestHosts, userAgent()).get("$origin/api/v1/health")
            val parsed = health?.let { HealthStatusParser.parse(it.body) }
            runOnUiThread {
                if (gen != generation || isDestroyed || screen != Screen.SETUP) return@runOnUiThread
                if (health != null && health.code == 200 && parsed?.ok == true) {
                    testStatus.setTextColor(getColor(R.color.success_text))
                    testStatus.text = if (parsed.version != null) {
                        getString(R.string.connected_version, parsed.version)
                    } else {
                        getString(R.string.connected)
                    }
                } else {
                    testStatus.setTextColor(getColor(R.color.danger_text))
                    testStatus.text = getString(R.string.test_failed)
                }
            }
        }
    }

    private fun saveAndOpen() {
        val origin = normalizedField()
        if (origin == null) {
            testStatus.setTextColor(getColor(R.color.danger_text))
            testStatus.text = getString(R.string.bad_url)
            return
        }
        store.save(origin)
        beginOpen(origin)
    }

    private fun beginOpen(origin: String) {
        val gen = ++generation
        mainHandler.removeCallbacks(pageTimeout)
        showStatus(
            title = getString(R.string.connecting),
            body = getString(R.string.connecting_body),
            showActions = false,
        )
        io.execute {
            val fetcher = HttpPageFetcher(allowLocalTestHosts, userAgent())
            val result = ServerProbe.probe(origin) { url -> fetcher.get(url) }
            runOnUiThread {
                if (gen != generation || isDestroyed) return@runOnUiThread
                when (result.kind) {
                    PageKind.WEB -> loadWeb(origin)
                    PageKind.PLACEHOLDER -> showStatus(
                        title = getString(R.string.placeholder_title),
                        body = getString(R.string.placeholder_body),
                        showActions = true,
                    )
                    PageKind.OFFLINE -> showStatus(
                        title = getString(R.string.error_title),
                        body = getString(R.string.error_body),
                        showActions = true,
                    )
                }
            }
        }
    }

    private fun loadWeb(origin: String) {
        pageFailed = false
        webLoadedOnce = false
        clearHistoryOnNextFinish = true
        screen = Screen.WEB
        setupGroup.visibility = View.GONE
        statusGroup.visibility = View.GONE
        webView.visibility = View.VISIBLE
        armPageTimeout()
        webView.loadUrl(origin)
    }

    private fun showWebKeepingPage() {
        screen = Screen.WEB
        setupGroup.visibility = View.GONE
        statusGroup.visibility = View.GONE
        webView.visibility = View.VISIBLE
        capturePairingToken()
    }

    private fun showSetup(prefill: String) {
        screenBeforeSetup = screen
        screen = Screen.SETUP
        serverUrl.setText(prefill)
        testStatus.text = ""
        setupGroup.visibility = View.VISIBLE
        webView.visibility = View.GONE
        statusGroup.visibility = View.GONE
    }

    private fun openChangeServer() {
        screenBeforeSetup = screen
        showSetup(store.get() ?: serverUrl.text?.toString().orEmpty().ifBlank { ServerUrlPolicy.DEFAULT_URL })
    }

    private fun showStatus(title: String, body: String, showActions: Boolean) {
        screen = Screen.STATUS
        setupGroup.visibility = View.GONE
        webView.visibility = View.GONE
        statusGroup.visibility = View.VISIBLE
        statusTitle.text = title
        statusBody.text = body
        statusProgress.visibility = if (showActions) View.GONE else View.VISIBLE
        statusRetry.visibility = if (showActions) View.VISIBLE else View.GONE
        statusChangeServer.visibility = if (showActions) View.VISIBLE else View.GONE
        statusSettings.visibility = if (showActions) View.VISIBLE else View.GONE
    }

    private fun handleBack() {
        when (screen) {
            Screen.WEB -> {
                if (webView.canGoBack()) webView.goBack() else finish()
            }
            Screen.SETUP -> {
                if (webLoadedOnce && store.get() != null) showWebKeepingPage() else finish()
            }
            Screen.STATUS -> showSetup(store.get() ?: ServerUrlPolicy.DEFAULT_URL)
        }
    }

    private fun restore(state: Bundle) {
        val field = state.getString(STATE_FIELD).orEmpty()
        val restored = try {
            Screen.valueOf(state.getString(STATE_SCREEN) ?: Screen.SETUP.name)
        } catch (_: Exception) {
            Screen.SETUP
        }
        when (restored) {
            Screen.WEB -> {
                serverUrl.setText(field.ifBlank { store.get() ?: ServerUrlPolicy.DEFAULT_URL })
                showWebKeepingPage()
                val backForward = webView.restoreState(state)
                if (backForward == null) {
                    val origin = store.get()
                    if (origin != null) beginOpen(origin) else showSetup(ServerUrlPolicy.DEFAULT_URL)
                } else {
                    webLoadedOnce = true
                }
            }
            Screen.STATUS -> {
                serverUrl.setText(field)
                showStatus(
                    title = state.getString(STATE_TITLE).orEmpty(),
                    body = state.getString(STATE_BODY).orEmpty(),
                    showActions = state.getBoolean(STATE_ACTIONS, true),
                )
            }
            Screen.SETUP -> showSetup(field.ifBlank { ServerUrlPolicy.DEFAULT_URL })
        }
    }

    private fun normalizedField(): String? {
        return ServerUrlPolicy.normalizeServer(serverUrl.text?.toString().orEmpty(), allowLocalTestHosts)
    }

    private fun userAgent(): String {
        return "WaerhouseAndroid"
    }

    private fun openLocalModel() {
        if (!CtrlApp.installed) CtrlApp.install(this)
        startActivity(Intent(this, LocalModelActivity::class.java))
    }

    private fun openLocalChat() {
        if (!CtrlApp.installed) CtrlApp.install(this)
        startActivity(Intent(this, LocalChatActivity::class.java))
    }

    private fun refreshLocalChip() {
        if (!this::localChip.isInitialized) return
        if (!CtrlApp.installed) CtrlApp.install(this)
        val origin = store.get()
        io.execute {
            val settings = CtrlApp.instance.runtime.settings
            val reachable = origin != null && ServerHealth.reachable(origin)
            val localReady = CtrlApp.instance.runtime.engines.localReady(settings)
            val decision = FallbackSwitcher.decide(
                selected = settings.selectedProvider,
                mode = settings.fallbackMode,
                serverReachable = reachable,
                localReady = localReady,
            )
            val show = decision.usingLocal && settings.fallbackMode != FallbackMode.NEVER
            runOnUiThread {
                if (isDestroyed) return@runOnUiThread
                localChip.visibility = if (show && screen != Screen.SETUP) View.VISIBLE else View.GONE
            }
        }
    }

    private fun openSettings() {
        capturePairingToken()
        if (!CtrlApp.installed) CtrlApp.install(this)
        startActivity(Intent(this, SettingsActivity::class.java))
    }

    internal fun openPhoneSettingsForTest() = openSettings()

    private inner class ShellBridge {
        @android.webkit.JavascriptInterface
        fun openSettings() {
            runOnUiThread { this@MainActivity.openSettings() }
        }
    }

    private fun noteOpenChat() {
        if (!this::webView.isInitialized) return
        webView.evaluateJavascript("(function(){return location.hash||'';})()") { raw ->
            val hash = raw?.trim()?.removePrefix("\"")?.removeSuffix("\"").orEmpty()
            val chatId = hash.substringAfter("#/chat/", "").substringBefore("/").substringBefore("?")
            if (chatId.isBlank()) return@evaluateJavascript
            HostBridge.currentChatId = chatId
            io.execute {
                val chats = PhoneApi.chats()
                for (i in 0 until chats.length()) {
                    val chat = chats.optJSONObject(i) ?: continue
                    if (chat.optString("id") != chatId) continue
                    val ids = chat.optJSONArray("agent_ids") ?: continue
                    if (ids.length() > 0) HostBridge.currentAgentId = ids.optString(0)
                }
            }
        }
    }

    private fun capturePairingToken() {
        if (!this::webView.isInitialized) return
        webView.evaluateJavascript(
            "(function(){try{return localStorage.getItem('waerhouse.token')||'';}catch(e){return '';}})()",
        ) { raw ->
            val token = raw
                ?.trim()
                ?.removePrefix("\"")
                ?.removeSuffix("\"")
                ?.replace("\\\"", "")
                .orEmpty()
            if (token.isNotBlank() && token != "null") {
                store.saveToken(token)
            }
        }
    }

    private fun armPageTimeout() {
        mainHandler.removeCallbacks(pageTimeout)
        mainHandler.postDelayed(pageTimeout, PAGE_TIMEOUT_MS)
    }

    private fun enqueueDownload(url: String, userAgent: String, contentDisposition: String?, mimeType: String?) {
        if (!downloadAllowed(url)) {
            Toast.makeText(this, R.string.download_blocked, Toast.LENGTH_SHORT).show()
            return
        }
        if (Build.VERSION.SDK_INT >= 33 &&
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED
        ) {
            requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), REQUEST_NOTIFICATIONS)
        }
        val name = URLUtil.guessFileName(url, contentDisposition, mimeType)
        val request = DownloadManager.Request(Uri.parse(url)).apply {
            setMimeType(mimeType)
            addRequestHeader("User-Agent", userAgent)
            CookieManager.getInstance().getCookie(url)?.let { addRequestHeader("Cookie", it) }
            setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
            setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, name)
            setTitle(name)
        }
        val manager = getSystemService(DownloadManager::class.java)
        manager.enqueue(request)
        Toast.makeText(this, getString(R.string.download_started, name), Toast.LENGTH_SHORT).show()
    }

    private fun downloadAllowed(url: String): Boolean {
        val scheme = try {
            Uri.parse(url).scheme?.lowercase()
        } catch (_: Exception) {
            null
        }
        if (scheme == "https") return true
        return scheme == "http" && ServerUrlPolicy.navigationAllowed(url, allowLocalTestHosts)
    }

    private fun fileChooserIntent(params: WebChromeClient.FileChooserParams?): Intent {
        val types = acceptMimeTypes(params)
        val content = Intent(Intent.ACTION_GET_CONTENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            if (types.size <= 1) {
                type = types.firstOrNull() ?: "*/*"
            } else {
                type = "*/*"
                putExtra(Intent.EXTRA_MIME_TYPES, types)
            }
            putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
        }
        if (params?.isCaptureEnabled != true) return content
        val camera = cameraIntent() ?: return content
        return Intent.createChooser(content, getString(R.string.attach_file)).apply {
            putExtra(Intent.EXTRA_INITIAL_INTENTS, arrayOf(camera))
        }
    }

    private fun acceptMimeTypes(params: WebChromeClient.FileChooserParams?): Array<String> {
        val mapped = params?.acceptTypes
            ?.mapNotNull { token -> normalizeAccept(token) }
            ?.distinct()
            .orEmpty()
        if (mapped.isEmpty() || mapped.any { it == "*/*" }) return arrayOf("*/*")
        return mapped.toTypedArray()
    }

    private fun normalizeAccept(token: String?): String? {
        val value = token?.trim()?.lowercase().orEmpty()
        if (value.isEmpty()) return null
        if (value == "*/*" || value.endsWith("/*") || (value.contains("/") && !value.startsWith("."))) return value
        val ext = if (value.startsWith(".")) value else ".$value"
        return when (ext) {
            ".png" -> "image/png"
            ".jpg", ".jpeg" -> "image/jpeg"
            ".gif" -> "image/gif"
            ".webp" -> "image/webp"
            ".mp4", ".m4v" -> "video/mp4"
            ".mov" -> "video/quicktime"
            ".webm" -> "video/webm"
            ".mkv" -> "video/x-matroska"
            ".pdf" -> "application/pdf"
            ".txt", ".text", ".md", ".csv" -> "text/plain"
            ".json" -> "application/json"
            ".doc" -> "application/msword"
            ".docx" -> "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            ".ppt" -> "application/vnd.ms-powerpoint"
            ".pptx" -> "application/vnd.openxmlformats-officedocument.presentationml.presentation"
            ".xls" -> "application/vnd.ms-excel"
            ".xlsx" -> "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ".rtf" -> "application/rtf"
            else -> "*/*"
        }
    }

    private fun cameraIntent(): Intent? {
        val dir = File(cacheDir, "camera")
        if (!dir.exists() && !dir.mkdirs()) return null
        val file = File(dir, "capture-${System.currentTimeMillis()}.jpg")
        val uri = try {
            FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
        } catch (_: Exception) {
            return null
        }
        val capture = Intent(MediaStore.ACTION_IMAGE_CAPTURE).apply {
            putExtra(MediaStore.EXTRA_OUTPUT, uri)
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            clipData = ClipData.newRawUri("capture", uri)
        }
        val handlers = try {
            packageManager.queryIntentActivities(capture, PackageManager.MATCH_DEFAULT_ONLY)
        } catch (_: Exception) {
            emptyList()
        }
        if (handlers.isEmpty()) return null
        for (resolve in handlers) {
            grantUriPermission(
                resolve.activityInfo.packageName,
                uri,
                Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION,
            )
        }
        cameraFile = file
        cameraCapture = uri
        return capture
    }

    private fun chosenUris(data: Intent?): MutableList<Uri> {
        val uris = mutableListOf<Uri>()
        val clip = data?.clipData
        if (clip != null) {
            for (i in 0 until clip.itemCount) {
                clip.getItemAt(i)?.uri?.let { uris.add(it) }
            }
        }
        if (uris.isEmpty()) data?.data?.let { uris.add(it) }
        return uris
    }

    private fun takeCaptureIfWritten(): Uri? {
        val uri = cameraCapture
        val file = cameraFile
        cameraCapture = null
        cameraFile = null
        if (uri == null || file == null || !file.exists() || file.length() <= 0L) {
            file?.delete()
            return null
        }
        return uri
    }

    private fun discardCapture() {
        cameraCapture = null
        cameraFile?.delete()
        cameraFile = null
    }

    private fun blockedResponse(): WebResourceResponse {
        return WebResourceResponse(
            "text/plain",
            "utf-8",
            403,
            "Blocked",
            emptyMap(),
            ByteArrayInputStream(ByteArray(0)),
        )
    }

    companion object {
        private const val PAGE_TIMEOUT_MS = 20_000L
        private const val REQUEST_NOTIFICATIONS = 41
        private const val STATE_FIELD = "waerhouse_field"
        private const val STATE_SCREEN = "waerhouse_screen"
        private const val STATE_TITLE = "waerhouse_status_title"
        private const val STATE_BODY = "waerhouse_status_body"
        private const val STATE_ACTIONS = "waerhouse_status_actions"
    }
}
