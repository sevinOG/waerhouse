package dev.sevin.ctrl.agent

import android.os.Build
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.CtrlRuntime
import dev.sevin.ctrl.a11y.ChromeFeed
import dev.sevin.ctrl.a11y.CtrlAccessibilityService
import dev.sevin.ctrl.a11y.FeedSnapshot
import dev.sevin.ctrl.a11y.LockState
import dev.sevin.ctrl.a11y.SystemUiFeed
import dev.sevin.ctrl.capture.ScreenshotPolicy
import dev.sevin.ctrl.capture.ScreenshotResult
import dev.sevin.ctrl.capture.ScreenshotStep
import dev.sevin.ctrl.download.FileDownloader
import dev.sevin.ctrl.inference.ChatTurn
import dev.sevin.ctrl.inference.GenerateEvent
import dev.sevin.ctrl.inference.GenerateRequest
import dev.sevin.ctrl.inference.LlamaCppEngine
import dev.sevin.ctrl.inference.LocalFeed
import dev.sevin.ctrl.provider.ProviderId
import dev.sevin.ctrl.provider.ProviderParsers
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.atomic.AtomicBoolean

class AgentLoop(private val runtime: CtrlRuntime) {
    private val exceptionHandler = CoroutineExceptionHandler { _, error ->
        runtime.append("system", "Agent error: ${error.message}")
        runtime.log.append("AGENT_ERROR ${error.javaClass.simpleName}: ${error.message}")
        runtime.progress = "Idle"
        runtime.notifyChanged()
    }
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Default + exceptionHandler)
    private val stopFlag = AtomicBoolean(false)
    private val pauseFlag = AtomicBoolean(false)
    private var job: Job? = null
    private var confirmWait: CompletableDeferred<Boolean>? = null
    private val loopGuard = LoopGuard()
    private val recentActions = ArrayDeque<String>()
    private var clipboardFallbacks = 0
    private var lastActionResult: String = ""
    private var lastRequest: String = ""
    private var currentRequest: String = ""
    private val queuedNotes = ArrayDeque<String>()
    private val runReport = RunReport()
    private var awaitingContinue = false
    private var resumeExisting = false
    private var lastStopReason: String = ""
    private var countedSteps = 0
    private var pendingImage: String? = null
    private var ownAppNote: String = ""
    private val downloader by lazy { FileDownloader(CtrlApp.instance.app) }

    val running: Boolean get() = job?.isActive == true
    val canContinue: Boolean get() = awaitingContinue && !running

    fun submit(userText: String) {
        if (userText.isBlank()) return
        runtime.append("user", userText)
        if (running) {
            queuedNotes.addLast(userText)
            runReport.note("queued user message while running")
            runtime.append("system", "Queued that message into the current run.")
            runtime.log.append("QUEUED user message during run")
            return
        }
        val resume = RetryRequest.isRetry(userText) && lastRequest.isNotBlank()
        if (resume) {
            runtime.append("system", "Continuing previous request.")
            currentRequest = lastRequest
            resumeExisting = true
        } else {
            lastRequest = userText
            currentRequest = userText
            resumeExisting = false
        }
        startLoop(resetContext = !resumeExisting)
    }

    fun continueRun() {
        if (running) return
        if (lastRequest.isBlank() && currentRequest.isBlank()) return
        runtime.append("system", "Continuing previous request.")
        currentRequest = currentRequest.ifBlank { lastRequest }
        resumeExisting = true
        awaitingContinue = false
        startLoop(resetContext = false)
    }

    fun stop(message: String = "stopped: user", logLine: String = "stopped: user") {
        stopFlag.set(true)
        pauseFlag.set(false)
        awaitingContinue = false
        runtime.engines.llama.stop()
        runtime.engines.holdWarm = false
        confirmWait?.complete(false)
        job?.cancel()
        try {
            runtime.runStore.markIdle()
        } catch (_: Exception) {
        }
        lastStopReason = message
        runtime.endRunPower("stop")
        runtime.progress = "Stopped"
        runtime.append("system", message)
        runtime.log.append(logLine)
        if (job?.isActive != true) {
            publishReport(message, lastActionResult)
        }
        runtime.notifyChanged()
    }

    fun pause() {
        pauseFlag.set(true)
        runtime.progress = "Paused"
        runtime.notifyChanged()
    }

    fun resume() {
        pauseFlag.set(false)
        if (!running) {
            resumeExisting = lastRequest.isNotBlank()
            startLoop(resetContext = !resumeExisting)
        }
        runtime.notifyChanged()
    }

    fun resolveConfirm(accepted: Boolean) {
        confirmWait?.complete(accepted)
    }

    private fun startLoop(resetContext: Boolean) {
        stopFlag.set(false)
        pauseFlag.set(false)
        awaitingContinue = false
        if (resetContext) {
            loopGuard.reset()
            recentActions.clear()
            clipboardFallbacks = 0
            lastActionResult = ""
            queuedNotes.clear()
            runReport.reset()
            countedSteps = 0
            pendingImage = null
        } else {
            runReport.note("resumed existing context")
        }
        runtime.engines.holdWarm = true
        runtime.beginRunPower()
        runtime.overlay.setAgentMode(true)
        job = scope.launch { runLoop() }
    }

    private suspend fun runLoop() {
        var lastImage: String? = null
        var stopReason = "done"
        try {
            runtime.runStore.markRunning(currentRequest.ifBlank {
                runtime.messages.lastOrNull { it.role == "user" }?.text.orEmpty()
            })
            val settings = runtime.settings
            val config = settings.currentConfig()
            val decision = withContext(Dispatchers.IO) { runtime.engines.refreshDecision(settings) }
            var provider = decision.provider
            if (decision.usingLocal) {
                runtime.append("system", "Local model. ${decision.reason}.")
                runReport.note("local fallback: ${decision.reason}")
            }
            if (!providerReady(provider, config, settings)) {
                stopReason = runtime.messages.lastOrNull { it.role == "system" }?.text ?: "provider not ready"
                return
            }

            if (!resumeExisting) preparePerception()
            recoverIfNeeded()

            val maxSteps = settings.maxSteps
            var parseRetries = 0
            var turns = 0
            var graceUsed = 0
            val maxTurns = (maxSteps * 4).coerceAtLeast(maxSteps + 8)

            while (turns < maxTurns) {
                turns++
                val ceilingFeed = try {
                    CtrlAccessibilityService.instance?.let { readFeed(it) }
                } catch (_: Exception) {
                    null
                }
                if (countedSteps >= maxSteps) {
                    if (ceilingFeed != null && GraceSteps.allow(countedSteps, maxSteps, graceUsed, ceilingFeed)) {
                        graceUsed++
                        runReport.note("grace step $graceUsed for confirm dialog")
                    } else {
                        awaitingContinue = true
                        runtime.append("assistant", progressSummary())
                        runtime.append("system", "Reached the step ceiling. Send Continue or tap Continue to resume.")
                        runtime.log.append("stopped: max steps")
                        stopReason = "stopped: max steps"
                        break
                    }
                }
                if (stopFlag.get()) {
                    stopReason = "stopped: user"
                    break
                }
                while (pauseFlag.get() && !stopFlag.get()) delay(150)
                if (stopFlag.get()) {
                    stopReason = "stopped: user"
                    break
                }

                runtime.progress = "Step $countedSteps / $maxSteps"
                runtime.notifyChanged()
                runtime.overlay.setAgentMode(true)

                val recheckMs = if (runtime.engines.lastDecision.usingLocal) {
                    dev.sevin.ctrl.inference.FallbackProbe.LOCAL_RECHECK_MS
                } else {
                    0L
                }
                val stepDecision = withContext(Dispatchers.IO) {
                    runtime.engines.refreshDecision(settings, minIntervalMs = recheckMs)
                }
                if (stepDecision.provider != provider) {
                    provider = stepDecision.provider
                    if (stepDecision.usingLocal) {
                        runtime.append("system", "Local model. ${stepDecision.reason}.")
                        runReport.note("local fallback: ${stepDecision.reason}")
                    } else if (provider == ProviderId.WAERHOUSE) {
                        runtime.append("system", "Waerhouse server is reachable again.")
                        runReport.note("server reachable again")
                    }
                    if (!providerReady(provider, settings.currentConfig(), settings)) {
                        stopReason = "provider not ready"
                        break
                    }
                }

                val a11y = CtrlAccessibilityService.instance
                if (a11y == null) {
                    runtime.append("system", "Enable CTRL accessibility first.")
                    stopReason = "accessibility off"
                    break
                }
                recoverIfNeeded()
                val feed = readFeed(a11y)
                val device = currentDeviceState(a11y, feed)
                val sparse = feed.isSparse(settings.sparseThreshold)
                val visionOk = settings.screenshotsEnabled && modelSupportsVision(provider)
                var feedNote = ownAppNote
                if (pendingImage != null) {
                    lastImage = pendingImage
                    pendingImage = null
                    feedNote = "Screenshot attached."
                } else if (sparse && settings.screenshotsEnabled) {
                    val shot = captureScreenshot()
                    when {
                        shot.secureBlack -> feedNote = "Screenshot is black (FLAG_SECURE or protected surface)."
                        shot.error != null && shot.jpeg == null -> feedNote = shot.error ?: "Screenshot failed"
                        else -> {
                            lastImage = if (visionOk) shot.base64 else null
                            feedNote = if (visionOk) {
                                "Screenshot attached."
                            } else {
                                "Screenshot captured, but the current model is not vision-capable; feed only."
                            }
                        }
                    }
                    runtime.log.append("SCREENSHOT ${feedNote.take(80)}")
                }

                val turn = try {
                    complete(provider, feed, feedNote, lastImage, device)
                } catch (e: Exception) {
                    runtime.append("system", "stopped: error ${e.message}")
                    runtime.log.append("MODEL_ERROR ${e.message}")
                    runReport.failure("model: ${e.message}")
                    stopReason = "stopped: error ${e.message}"
                    break
                } finally {
                    lastImage = null
                }

                if (StepAccounting.isFailedParse(turn)) {
                    parseRetries++
                    runReport.retry("failed parse")
                    runtime.log.append("PARSE_RETRY ${turn.assistantText.take(80)}")
                    if (parseRetries >= 3) {
                        runtime.append("system", "stopped: error could not parse model output")
                        stopReason = "stopped: error parse"
                        break
                    }
                    continue
                }
                parseRetries = 0

                if (turn.assistantText.isNotBlank() && turn.calls.isEmpty()) {
                    runtime.append("assistant", turn.assistantText)
                }

                if (turn.calls.isEmpty()) {
                    if (turn.assistantText.isBlank()) runtime.append("assistant", "(no action)")
                    stopReason = "done"
                    break
                }

                var finished = false
                val batch = BatchActions.take(turn.calls)
                if (turn.calls.size > BatchActions.MAX_PER_TURN) {
                    runReport.note("truncated batch to ${BatchActions.MAX_PER_TURN} actions")
                }
                var countedThisTurn = false
                var liveFeed = feed
                for (call in batch) {
                    if (stopFlag.get()) break
                    val target = when (call) {
                        is ToolCall.Tap -> call.index?.let { liveFeed.node(it) }
                        is ToolCall.TypeText -> call.index?.let { liveFeed.node(it) }
                        else -> null
                    }
                    val downloadBytes = if (call is ToolCall.DownloadUrl) {
                        withContext(Dispatchers.IO) {
                            downloader.contentLength(resolveDownloadUrl(call).first)
                        }
                    } else {
                        -1L
                    }
                    val risk = RiskyActionClassifier.classify(call, target, downloadBytes)
                    if (risk.blocked) {
                        runtime.append("system", risk.reason)
                        runtime.log.append("BLOCK ${call.name} ${risk.reason}")
                        runReport.failure("blocked ${call.name}")
                        continue
                    }
                    if (risk.requiresConfirm) {
                        val skip = AutoApprove.shouldSkipConfirm(
                            risk.kind,
                            settings.autoApproveActions,
                            settings.autoApprovePayments,
                        )
                        if (skip) {
                            val line = "AUTO-APPROVE ${risk.kind}: ${describe(call)}"
                            runtime.log.append(line)
                            runReport.note(line)
                        } else {
                            val ok = awaitConfirm("${risk.reason}: ${describe(call)}")
                            if (!ok) {
                                runtime.append("system", "Denied: ${describe(call)}")
                                runtime.log.append("DENY ${describe(call)}")
                                finished = true
                                stopReason = "denied"
                                break
                            }
                        }
                    }
                    val screenBefore = liveFeed.json
                    val started = System.currentTimeMillis()
                    val result = execute(call)
                    val elapsed = System.currentTimeMillis() - started
                    lastActionResult = result
                    rememberAction("${describe(call)} -> $result")
                    if (!countedThisTurn && StepAccounting.countsAsStep(call)) {
                        countedSteps++
                        runReport.countStep()
                        countedThisTurn = true
                    }
                    if (elapsed >= 3_000) runReport.slow("${describe(call)} ${elapsed}ms")
                    if (!LoopGuard.isOk(result) && call !is ToolCall.Wait && call !is ToolCall.WaitFor) {
                        runReport.failure("${describe(call)} -> $result")
                    }
                    runtime.log.append("STEP $countedSteps ${describe(call)} -> $result")
                    runtime.progress = "Step $countedSteps / $maxSteps: ${call.name}"
                    runtime.notifyChanged()
                    liveFeed = try {
                        readFeed(a11y)
                    } catch (_: Exception) {
                        liveFeed
                    }
                    val screenAfter = liveFeed.json.ifBlank { screenBefore }
                    if (call !is ToolCall.AskUser && call !is ToolCall.Done &&
                        call !is ToolCall.Reply && call !is ToolCall.Diagnostics &&
                        call !is ToolCall.Wait && call !is ToolCall.WaitFor &&
                        loopGuard.observe(LoopGuard.signature(call), result, screenAfter)
                    ) {
                        runtime.append(
                            "assistant",
                            "I repeated the same action without progress ($result). What should I do next?",
                        )
                        runtime.append("system", "stopped: loop guard")
                        runtime.log.append("stopped: loop guard")
                        stopReason = "stopped: loop guard"
                        finished = true
                        break
                    }
                    when (call) {
                        is ToolCall.AskUser -> {
                            runtime.append("assistant", call.question)
                            finished = true
                            stopReason = "asked user"
                        }
                        is ToolCall.Done -> {
                            runtime.append("assistant", call.summary.ifBlank { "Done." })
                            finished = true
                            stopReason = "done"
                        }
                        is ToolCall.Reply -> {
                            runtime.append("assistant", call.text.ifBlank { turn.assistantText.ifBlank { "OK." } })
                            finished = true
                            stopReason = "done"
                        }
                        is ToolCall.Diagnostics -> {
                            runtime.append("assistant", result)
                        }
                        else -> {}
                    }
                    if (finished) break
                }
                if (finished) break
            }
        } catch (e: CancellationException) {
            stopReason = lastStopReason.ifBlank { "stopped: user" }
            throw e
        } catch (e: Exception) {
            runtime.append("system", "stopped: error ${e.message}")
            runtime.log.append("AGENT_ERROR ${e.javaClass.simpleName}: ${e.message}")
            runReport.failure(e.message ?: "error")
            stopReason = "stopped: error ${e.message}"
        } finally {
            lastImage = null
            pendingImage = null
            lastStopReason = stopReason
            runtime.overlay.setAgentMode(false)
            if (!awaitingContinue) {
                runtime.engines.holdWarm = false
                runtime.endRunPower(stopReason)
                try {
                    runtime.runStore.markIdle()
                } catch (_: Exception) {
                }
                runtime.progress = "Idle"
            } else {
                runtime.progress = "Waiting for Continue"
            }
            publishReport(stopReason, lastActionResult)
            runtime.notifyChanged()
        }
    }

    private fun rememberAction(line: String) {
        recentActions.addLast(line)
        while (recentActions.size > 12) recentActions.removeFirst()
    }

    private fun actionContext(): String {
        if (recentActions.isEmpty() && lastActionResult.isBlank()) return ""
        return buildString {
            if (lastActionResult.isNotBlank()) {
                append("Last action result: ").append(lastActionResult).append('\n')
            }
            if (recentActions.isNotEmpty()) {
                append("Recent actions and results:\n")
                recentActions.forEach { append("- ").append(it).append('\n') }
            }
            if (queuedNotes.isNotEmpty()) {
                append("New user messages during this run:\n")
                queuedNotes.forEach { append("- ").append(it).append('\n') }
            }
        }
    }

    private suspend fun complete(
        provider: ProviderId,
        feed: FeedSnapshot,
        feedNote: String,
        imageB64: String?,
        device: DeviceState,
    ): ParsedTurn {
        val feedJson = feed.json
        val system = SYSTEM_PROMPT
        val history = runtime.messages.takeLast(16)
        if (provider == ProviderId.LOCAL) {
            runtime.engines.ensureLoaded(runtime.settings)
            runtime.engines.touch()
            val messages = dev.sevin.ctrl.inference.LocalPrompt.messages(
                request = currentRequest,
                device = device.render(),
                feed = LocalFeed.trim(feed),
                note = feedNote,
            )
            val out = StringBuilder()
            val startedAt = android.os.SystemClock.elapsedRealtime()
            var tokenCount = 0
            runtime.progress = "thinking… 0 tokens"
            runtime.notifyChanged()
            runtime.engines.llama.generate(
                GenerateRequest(messages, grammar = LlamaCppEngine.TOOL_GRAMMAR, maxTokens = 192, temperature = 0.1f),
            ) { event ->
                when (event) {
                    is GenerateEvent.Token -> {
                        out.append(event.text)
                        tokenCount++
                        val elapsed = (android.os.SystemClock.elapsedRealtime() - startedAt).coerceAtLeast(1L)
                        val tps = tokenCount * 1000.0 / elapsed
                        runtime.progress = "thinking… $tokenCount tokens, ${"%.1f".format(tps)} tok/s"
                        runtime.notifyChanged()
                    }
                    is GenerateEvent.Completed -> if (out.isEmpty()) out.append(event.text)
                    is GenerateEvent.Failed -> throw IllegalStateException(event.message)
                }
            }
            val stats = runtime.engines.llama.lastStats
            if (stats.isNotBlank()) {
                runReport.note(stats)
                runtime.log.append("LOCAL $stats")
            }
            return ToolCallParser.parseContent(out.toString())
        }

        val messages = JSONArray()
        messages.put(JSONObject().put("role", "system").put("content", system))
        history.forEach {
            messages.put(JSONObject().put("role", it.role).put("content", it.text))
        }
        messages.put(
            JSONObject().put("role", "user").put(
                "content",
                "User request:\n$currentRequest\n${device.render()}\nCurrent screen feed (use #index to tap):\n$feedJson\n$feedNote\n${actionContext()}You may return up to 5 tool calls. Prefer open_url, download_url, launch_app, scroll_to, and wait_for over tapping through UIs.",
            ),
        )
        val body = runtime.client.chat(
            runtime.settings.currentConfig(),
            messages,
            TOOLS,
            imageB64,
        )
        return ToolCallParser.parseChatCompletion(body)
    }

    private suspend fun execute(call: ToolCall): String {
        val a11y = CtrlAccessibilityService.instance ?: return "accessibility unavailable"
        return try {
            when (call) {
                is ToolCall.Screenshot -> captureAndHoldScreenshot()
                is ToolCall.DownloadUrl -> downloadNow(call)
                is ToolCall.Wait -> {
                    delay(call.ms.coerceIn(50, 10_000).toLong())
                    "ok"
                }
                is ToolCall.WaitFor -> waitForText(a11y, call)
                is ToolCall.ScrollTo -> withContext(Dispatchers.Main) { a11y.scrollTo(call.text) }
                is ToolCall.Diagnostics -> withContext(Dispatchers.Main) { collectDiagnostics() }
                else -> withContext(Dispatchers.Main) {
                    when (call) {
                        is ToolCall.Tap -> {
                            when {
                                call.index != null -> a11y.tapIndex(call.index, call.longPress)
                                call.x != null && call.y != null ->
                                    if (a11y.tapPoint(call.x, call.y, call.longPress)) "ok" else "tap failed: gesture dispatch failed"
                                else -> "tap failed: missing index or coordinates"
                            }
                        }
                        is ToolCall.TypeText -> {
                            val allowPaste = clipboardFallbacks < 3
                            val typed = a11y.setText(call.index, call.text, allowPaste)
                            if (typed.startsWith("pasted")) clipboardFallbacks++
                            if (!allowPaste && typed == "set_text ignored by app") {
                                "clipboard fallback cap reached"
                            } else {
                                typed
                            }
                        }
                        is ToolCall.Swipe -> if (a11y.swipe(call.x1, call.y1, call.x2, call.y2, call.durationMs)) "ok" else "swipe failed"
                        is ToolCall.Scroll -> if (a11y.scroll(call.index, call.direction)) "ok" else "scroll failed"
                        is ToolCall.Global -> if (a11y.global(call.action)) "ok" else "global failed"
                        is ToolCall.OpenApp -> if (a11y.openApp(call.target)) "launched ${call.target}" else "open_app failed"
                        is ToolCall.LaunchApp -> if (a11y.openApp(call.target)) "launched ${call.target}" else "launch_app failed"
                        is ToolCall.OpenUrl -> if (a11y.openUrl(call.url)) "opened ${call.url}" else "open_url failed"
                        is ToolCall.AskUser -> "asked user"
                        is ToolCall.Done -> "done"
                        is ToolCall.Reply -> "replied"
                        else -> "unsupported ${call.name}"
                    }
                }
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            "error: ${e.message}"
        }
    }

    private suspend fun captureAndHoldScreenshot(): String {
        if (!runtime.settings.screenshotsEnabled) return "screenshot failed: screenshots disabled"
        val shot = captureScreenshot()
        if (shot.jpeg == null || shot.base64.isNullOrBlank()) {
            return shot.error ?: "screenshot failed"
        }
        val config = runtime.settings.currentConfig()
        val visionOk = modelSupportsVision(config.provider)
        pendingImage = if (visionOk) shot.base64 else null
        return if (visionOk) {
            "screenshot captured and attached to the next request"
        } else {
            "screenshot captured, but ${config.model.ifBlank { "the selected model" }} is not vision-capable; feed only"
        }
    }

    private suspend fun downloadNow(call: ToolCall.DownloadUrl): String {
        val (url, filename) = resolveDownloadUrl(call)
        runtime.progress = "Downloading $filename"
        runtime.notifyChanged()
        val result = withContext(Dispatchers.IO) {
            downloader.download(url, filename) { progress ->
                runtime.progress = progress.message
                runtime.notifyChanged()
            }
        }
        return if (result.ok) "downloaded $filename to Downloads" else result.message
    }

    private fun resolveDownloadUrl(call: ToolCall.DownloadUrl): Pair<String, String> {
        var url = call.url.trim()
        var filename = call.filename.trim()
        if (HfLinks.isHuggingFace(url)) {
            val repo = HfResolver.repoFromUrl(url)
            val file = HfResolver.fileFromUrl(url) ?: filename.ifBlank { null }
            if (repo != null && file.isNullOrBlank()) {
                val api = try {
                    downloader.fetchText(HfLinks.apiUrl(repo))
                } catch (_: Exception) {
                    null
                }
                url = HfResolver.downloadUrl(url, filename, api)
                filename = filename.ifBlank { HfResolver.fileFromUrl(url).orEmpty() }
            } else {
                url = HfResolver.downloadUrl(url, filename)
                filename = filename.ifBlank { file.orEmpty() }
            }
        }
        if (filename.isBlank()) filename = url.substringAfterLast('/').substringBefore('?').ifBlank { "download.bin" }
        return url to filename
    }

    private suspend fun waitForText(a11y: CtrlAccessibilityService, call: ToolCall.WaitFor): String {
        val timeout = call.timeoutMs.coerceIn(250, 30_000)
        val started = System.currentTimeMillis()
        while (System.currentTimeMillis() - started < timeout) {
            val found = try {
                withContext(Dispatchers.Main) {
                    a11y.currentFeed()
                    a11y.feedContains(call.text)
                }
            } catch (_: Exception) {
                false
            }
            if (found) return "found ${call.text}"
            delay(250)
        }
        return "wait_for failed: '${call.text}' not found"
    }

    private suspend fun awaitConfirm(reason: String): Boolean {
        val deferred = CompletableDeferred<Boolean>()
        confirmWait = deferred
        runtime.overlay.showConfirm(reason)
        runtime.progress = "Waiting for confirm"
        runtime.notifyChanged()
        val result = deferred.await()
        runtime.overlay.hideConfirm()
        confirmWait = null
        return result
    }

    private fun modelSupportsVision(provider: ProviderId): Boolean {
        val model = runtime.settings.model(provider)
        val cached = runtime.settings.cachedModelsJson(provider)
        return VisionSupport.isVisionCapable(provider, model, cached)
    }

    private fun describe(call: ToolCall): String = when (call) {
        is ToolCall.Tap -> "tap ${call.index ?: "${call.x},${call.y}"}"
        is ToolCall.TypeText -> "type '${call.text.take(40)}'"
        is ToolCall.Swipe -> "swipe"
        is ToolCall.Scroll -> "scroll ${call.direction}"
        is ToolCall.Global -> "global ${call.action}"
        is ToolCall.OpenApp -> "open ${call.target}"
        is ToolCall.LaunchApp -> "launch ${call.target}"
        is ToolCall.OpenUrl -> "open_url ${call.url}"
        is ToolCall.DownloadUrl -> "download ${call.filename.ifBlank { call.url }}"
        is ToolCall.ScrollTo -> "scroll_to ${call.text}"
        is ToolCall.WaitFor -> "wait_for ${call.text}"
        is ToolCall.Wait -> "wait ${call.ms}"
        is ToolCall.Screenshot -> "screenshot"
        is ToolCall.AskUser -> "ask"
        is ToolCall.Done -> "done"
        is ToolCall.Reply -> "reply"
        is ToolCall.Diagnostics -> "diagnostics"
    }

    private suspend fun preparePerception() {
        val a11y = CtrlAccessibilityService.instance ?: return
        repeat(8) {
            val ready = try {
                withContext(Dispatchers.Main) { a11y.hasUsableAppWindow() }
            } catch (_: Exception) {
                false
            }
            if (ready) return
            delay(150)
        }
        try {
            val windows = withContext(Dispatchers.Main) { a11y.describeWindows() }
            runtime.log.append("WINDOW_LIST $windows")
        } catch (_: Exception) {
        }
    }

    private suspend fun readFeed(a11y: CtrlAccessibilityService): FeedSnapshot {
        return try {
            var feed = withContext(Dispatchers.Main) { a11y.currentFeed() }
            if (ChromeFeed.needsRefresh(feed, runtime.settings.sparseThreshold)) {
                repeat(10) {
                    delay(200)
                    feed = withContext(Dispatchers.Main) { a11y.currentFeed() }
                    if (!ChromeFeed.needsRefresh(feed, runtime.settings.sparseThreshold)) return feed
                }
            }
            feed
        } catch (e: Exception) {
            runtime.log.append("FEED_ERROR ${e.message}")
            runtime.feed
        }
    }

    private fun currentDeviceState(a11y: CtrlAccessibilityService, feed: FeedSnapshot): DeviceState {
        val locked = try { a11y.isKeyguardLocked() } catch (_: Exception) { LockState.isLocked(feed.locked) }
        return DeviceState(
            keyguardLocked = locked,
            isInteractive = runtime.isInteractive(),
            foregroundPackage = feed.packageName.ifBlank { "unknown" },
        )
    }

    private suspend fun recoverIfNeeded() {
        val a11y = CtrlAccessibilityService.instance ?: return
        val locked = try {
            withContext(Dispatchers.Main) { a11y.isKeyguardLocked() }
        } catch (_: Exception) {
            false
        }
        val interactive = runtime.isInteractive()
        if (locked && !interactive) {
            runtime.wakeAndDismissKeyguard()
            runReport.recovery("woke screen and requested keyguard dismiss")
            delay(400)
        } else if (locked) {
            runtime.notifyLockedOnce()
            runReport.recovery("keyguard locked; asked user to unlock")
        }
        val feed = readFeed(a11y)
        val usable = try {
            withContext(Dispatchers.Main) { a11y.hasUsableAppWindow() }
        } catch (_: Exception) {
            false
        }
        if (ownAppInFront(feed)) {
            ownAppNote = dev.sevin.ctrl.inference.LocalPrompt.OWN_APP_NOTE
            runReport.note("own app in front; model decides whether to leave")
            runtime.log.append("OWN_APP feed pkg=${feed.packageName}")
            return
        }
        ownAppNote = ""
        if (!usable || SystemUiFeed.looksLikeSystemUiOnly(feed)) {
            runReport.note("SystemUI-only feed; leaving navigation to the model")
            runtime.log.append("SYSTEMUI feed pkg=${feed.packageName}")
        }
    }

    private fun ownAppInFront(feed: FeedSnapshot): Boolean {
        if (runtime.mainActivityForeground) return true
        val host = dev.sevin.ctrl.a11y.TargetResolver.CTRL_PACKAGE
        return feed.packageName == host || feed.packageName == "dev.sevin.waerhouse"
    }

    private fun progressSummary(): String {
        val recent = recentActions.takeLast(5).joinToString("; ").ifBlank { "no counted actions yet" }
        val where = runtime.feed.packageName.ifBlank { "unknown" }
        return "Progress: ${runReport.stepsUsed} steps used. Last actions: $recent. Now on $where. Last result: ${lastActionResult.ifBlank { "none" }}."
    }

    private fun publishReport(stopReason: String, stuckAt: String) {
        val report = runReport.render(stopReason, stuckAt)
        runtime.append("system", report)
        runtime.log.append("RUN_REPORT $report")
    }

    private suspend fun captureScreenshot(): ScreenshotResult {
        val a11y = CtrlAccessibilityService.instance
        val first = ScreenshotPolicy.firstStep(
            sdkInt = Build.VERSION.SDK_INT,
            a11yConnected = a11y != null,
            screenshotsEnabled = runtime.settings.screenshotsEnabled,
        )
        if (first == ScreenshotStep.USE_A11Y && a11y != null) {
            val a11yShot = try {
                withContext(Dispatchers.IO) {
                    if (Build.VERSION.SDK_INT >= 30) a11y.captureA11yScreenshot()
                    else ScreenshotResult(null, null, false, "a11y screenshot requires API 30")
                }
            } catch (e: Exception) {
                ScreenshotResult(null, null, false, e.message ?: "a11y screenshot failed")
            }
            if (a11yShot.jpeg != null) return a11yShot
            runtime.log.append("SCREENSHOT a11y miss: ${a11yShot.error}")
        }
        if (runtime.capture.ready) {
            val projected = try {
                withContext(Dispatchers.IO) {
                    runtime.overlay.hideForCapture()
                    try {
                        runtime.capture.capture()
                    } finally {
                        runtime.overlay.restoreAfterCapture()
                    }
                }
            } catch (e: Exception) {
                runtime.capture.stop()
                ScreenshotResult(null, null, false, e.message ?: "projection screenshot failed")
            }
            if (projected.jpeg != null) return projected
            runtime.log.append("SCREENSHOT projection miss: ${projected.error}")
        }
        runtime.promptScreenshotConsent()
        runtime.append("system", "Screenshot needs permission. Allow it from the notification if the prompt does not appear.")
        repeat(40) {
            if (runtime.capture.ready) {
                return try {
                    withContext(Dispatchers.IO) {
                        runtime.overlay.hideForCapture()
                        try {
                            runtime.capture.capture()
                        } finally {
                            runtime.overlay.restoreAfterCapture()
                        }
                    }
                } catch (e: Exception) {
                    ScreenshotResult(null, null, false, e.message ?: "screenshot failed after consent")
                }
            }
            delay(200)
        }
        return ScreenshotResult(null, null, false, "screenshot consent requested")
    }

    private fun collectDiagnostics(): String {
        val a11y = CtrlAccessibilityService.instance
        val feed = runtime.feed
        val report = DiagnosticsReport(
            versionName = "0.1.6",
            feedPackage = feed.packageName.ifBlank { "unknown" },
            feedNodes = feed.nodes.size,
            feedMeaningful = feed.meaningfulCount,
            feedSparse = feed.isSparse(runtime.settings.sparseThreshold),
            locked = a11y?.isKeyguardLocked() ?: LockState.isLocked(feed.locked),
            windowList = a11y?.describeWindows() ?: feed.windowList.ifBlank { "(accessibility off)" },
            accessibilityOn = runtime.accessibilityOn(),
            overlayGranted = runtime.overlayGranted(),
            overlayShowing = runtime.overlay.showing,
            notificationsGranted = runtime.notificationsGranted(),
            screenshotsEnabled = runtime.settings.screenshotsEnabled,
            a11yScreenshotAvailable = a11y?.canTakeA11yScreenshot() == true,
            mediaProjectionReady = runtime.capture.ready,
            lastErrors = runtime.log.lastLines(12),
            lastActionResult = lastActionResult,
            progress = runtime.progress,
            localEngine = runtime.engines.llama.lastStats.ifBlank {
                val stats = runtime.engines.llama.stats()
                "loaded=${stats.loaded} backend=${stats.backend} ${runtime.engines.lastDecision.reason}"
            },
        )
        return report.render()
    }

    private fun providerReady(
        provider: ProviderId,
        config: dev.sevin.ctrl.provider.ProviderConfig,
        settings: dev.sevin.ctrl.settings.SecureSettings,
    ): Boolean {
        if (provider == ProviderId.LOCAL) {
            if (!runtime.engines.localReady(settings)) {
                val message = "Download or import a GGUF on the Local model screen"
                runtime.append("system", message)
                return false
            }
            return true
        }
        ProviderParsers.validateConfig(config.copy(provider = provider))?.let {
            runtime.append("system", it)
            return false
        }
        if (config.model.isBlank()) {
            runtime.append("system", "Pick a model in Settings.")
            return false
        }
        return true
    }

    companion object {
        const val LOCAL_SYSTEM_PROMPT = dev.sevin.ctrl.inference.LocalPrompt.SYSTEM

        const val SYSTEM_PROMPT = """You operate an Android phone through CTRL. You receive a compact accessibility feed. Each node has index i. Prefer tap/type by index. Use coordinate taps only as a fallback.
Prefer high-level actions over tapping through UIs: open_url {url}, download_url {url,filename}, launch_app {package or name}, scroll_to {text}, wait_for {text,timeout}.
For Hugging Face files, resolve the repo with https://huggingface.co/api/models/<repo> (siblings) and call download_url with the /resolve/main/<file> link.
You may return up to 5 actions in one response. They run in order and count as one step.
Tools: tap {index|x,y,long}, type {text,index}, swipe {x1,y1,x2,y2}, scroll {index,direction}, global {action: back|home|recents|notifications|quick_settings}, open_app {target}, launch_app {target}, open_url {url}, download_url {url,filename}, scroll_to {text}, wait_for {text,timeout}, wait {ms}, screenshot, diagnostics, reply {text}, ask_user {question}, done {summary}.
If the user asks a question about CTRL itself, what is broken, or anything that needs no phone action, call diagnostics and/or reply. Do not tap or open apps for those questions.
Each step includes device_state with keyguardLocked, isInteractive, and foregroundPackage. The phone is locked only when keyguardLocked=true. Do not infer lock from SystemUI, status bar, or notification shade nodes.
Never type into password fields. Ask before send, pay, delete, uninstall, or permission changes.
Read the last action result. If type did not land, do not keep retrying the same type call.
If a tap N failed, read why and pick another index or the clickable ancestor. If the feed is sparse, call screenshot. When finished, call done or reply.
If the CTRL chat panel is covering the target, tap its minimize button."""

        val TOOLS: JSONArray = JSONArray().apply {
            fun tool(name: String, desc: String, props: JSONObject, required: List<String> = emptyList()) {
                put(
                    JSONObject()
                        .put("type", "function")
                        .put(
                            "function",
                            JSONObject()
                                .put("name", name)
                                .put("description", desc)
                                .put(
                                    "parameters",
                                    JSONObject()
                                        .put("type", "object")
                                        .put("properties", props)
                                        .put("required", JSONArray(required)),
                                ),
                        ),
                )
            }
            tool("tap", "Tap a node index or coordinates", JSONObject()
                .put("index", JSONObject().put("type", "integer"))
                .put("x", JSONObject().put("type", "integer"))
                .put("y", JSONObject().put("type", "integer"))
                .put("long", JSONObject().put("type", "boolean")))
            tool("type", "Set text in an editable field", JSONObject()
                .put("text", JSONObject().put("type", "string"))
                .put("index", JSONObject().put("type", "integer")), listOf("text"))
            tool("swipe", "Swipe between coordinates", JSONObject()
                .put("x1", JSONObject().put("type", "integer"))
                .put("y1", JSONObject().put("type", "integer"))
                .put("x2", JSONObject().put("type", "integer"))
                .put("y2", JSONObject().put("type", "integer")))
            tool("scroll", "Scroll a node or the screen", JSONObject()
                .put("index", JSONObject().put("type", "integer"))
                .put("direction", JSONObject().put("type", "string")))
            tool("global", "Global navigation action", JSONObject()
                .put("action", JSONObject().put("type", "string")), listOf("action"))
            tool("open_app", "Open an app by name or package", JSONObject()
                .put("target", JSONObject().put("type", "string")), listOf("target"))
            tool("launch_app", "Launch an app by package or name", JSONObject()
                .put("target", JSONObject().put("type", "string")), listOf("target"))
            tool("open_url", "Open a URL in the browser", JSONObject()
                .put("url", JSONObject().put("type", "string")), listOf("url"))
            tool("download_url", "Download a file straight to Downloads", JSONObject()
                .put("url", JSONObject().put("type", "string"))
                .put("filename", JSONObject().put("type", "string")), listOf("url"))
            tool("scroll_to", "Scroll until text is visible", JSONObject()
                .put("text", JSONObject().put("type", "string")), listOf("text"))
            tool("wait_for", "Wait until text appears", JSONObject()
                .put("text", JSONObject().put("type", "string"))
                .put("timeout", JSONObject().put("type", "integer")), listOf("text"))
            tool("wait", "Wait milliseconds", JSONObject()
                .put("ms", JSONObject().put("type", "integer")))
            tool("screenshot", "Capture a screenshot and attach it to the next request", JSONObject())
            tool("diagnostics", "Return CTRL feed stats, windows, permissions, and last errors", JSONObject())
            tool("reply", "Answer the user without taking a phone action", JSONObject()
                .put("text", JSONObject().put("type", "string")), listOf("text"))
            tool("ask_user", "Ask the user a question", JSONObject()
                .put("question", JSONObject().put("type", "string")), listOf("question"))
            tool("done", "Finish the task", JSONObject()
                .put("summary", JSONObject().put("type", "string")))
        }
    }
}
