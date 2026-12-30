package dev.sevin.ctrl.phone

import android.os.Handler
import android.os.Looper
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.a11y.CtrlAccessibilityService
import dev.sevin.ctrl.agent.AutoApprove
import dev.sevin.ctrl.agent.RiskyActionClassifier
import dev.sevin.ctrl.agent.ToolCall
import org.json.JSONObject
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

/** Runs one phone tool on the accessibility layer, with the same safety rules as the old agent loop. */
object PhoneToolRunner {
    private var steps = 0

    fun resetSteps() {
        steps = 0
    }

    fun run(job: JSONObject): String {
        val settings = CtrlApp.instance.runtime.settings
        if (steps >= settings.maxSteps) return "Step limit reached."
        steps += 1
        val name = job.optString("name")
        val args = job.optJSONObject("arguments") ?: JSONObject()
        val a11y = CtrlAccessibilityService.instance ?: return "accessibility unavailable"
        return try {
            when (name) {
                "phone_screen" -> readScreen(a11y)
                "phone_wait_for" -> waitFor(a11y, args.optString("text"), args.optInt("timeout_ms", 8000))
                "phone_screenshot" -> screenshot()
                else -> {
                    val call = toCall(name, args) ?: return "unsupported $name"
                    val target = targetOf(call)
                    val risk = RiskyActionClassifier.classify(call, target)
                    if (risk.blocked) return risk.reason
                    if (risk.requiresConfirm && !AutoApprove.shouldSkipConfirm(
                            risk.kind,
                            settings.autoApproveActions,
                            settings.autoApprovePayments,
                        )
                    ) {
                        CtrlApp.instance.runtime.overlay.showConfirm(risk.reason)
                        val ok = PhoneConfirm.ask()
                        CtrlApp.instance.runtime.overlay.hideConfirm()
                        if (!ok) return "denied: ${risk.reason}"
                    }
                    val result = onMain { execute(a11y, call) }
                    if (call is ToolCall.OpenApp || call is ToolCall.LaunchApp || call is ToolCall.OpenUrl) {
                        if (result.startsWith("launched") || result.startsWith("opened")) {
                            return result + "\n" + screenStatus(a11y)
                        }
                    }
                    result
                }
            }
        } catch (e: Exception) {
            "error: ${e.message}"
        }
    }

    private fun toCall(name: String, args: JSONObject): ToolCall? = when (name) {
        "phone_tap" -> ToolCall.Tap(
            index = args.optIntOrNull("index"),
            x = args.optIntOrNull("x"),
            y = args.optIntOrNull("y"),
            longPress = args.optBoolean("long_press"),
        )
        "phone_type" -> ToolCall.TypeText(args.optString("text"), args.optIntOrNull("index"))
        "phone_swipe" -> ToolCall.Swipe(
            args.optInt("x1"), args.optInt("y1"), args.optInt("x2"), args.optInt("y2"),
            args.optInt("duration_ms", 300),
        )
        "phone_scroll" -> ToolCall.Scroll(args.optIntOrNull("index"), args.optString("direction", "down"))
        "phone_global" -> ToolCall.Global(args.optString("action"))
        "phone_open_app" -> ToolCall.OpenApp(args.optString("target"))
        "phone_launch_app" -> ToolCall.LaunchApp(args.optString("target"))
        "phone_open_url" -> ToolCall.OpenUrl(args.optString("url"))
        else -> null
    }

    private fun targetOf(call: ToolCall) = when (call) {
        is ToolCall.Tap -> call.index?.let { CtrlApp.instance.runtime.feed.node(it) }
        is ToolCall.TypeText -> call.index?.let { CtrlApp.instance.runtime.feed.node(it) }
        else -> null
    }

    private fun execute(a11y: CtrlAccessibilityService, call: ToolCall): String = when (call) {
        is ToolCall.Tap -> when {
            call.index != null -> a11y.tapIndex(call.index, call.longPress)
            call.x != null && call.y != null -> if (a11y.tapPoint(call.x, call.y, call.longPress)) "ok" else "tap failed"
            else -> "tap failed: missing index or coordinates"
        }
        is ToolCall.TypeText -> a11y.setText(call.index, call.text, true)
        is ToolCall.Swipe -> if (a11y.swipe(call.x1, call.y1, call.x2, call.y2, call.durationMs)) "ok" else "swipe failed"
        is ToolCall.Scroll -> if (a11y.scroll(call.index, call.direction)) "ok" else "scroll failed"
        is ToolCall.Global -> if (a11y.global(call.action)) "ok" else "global failed"
        is ToolCall.OpenApp -> if (a11y.openApp(call.target)) "launched ${call.target}" else "open_app failed"
        is ToolCall.LaunchApp -> if (a11y.openApp(call.target)) "launched ${call.target}" else "launch_app failed"
        is ToolCall.OpenUrl -> if (a11y.openUrl(call.url)) "opened ${call.url}" else "open_url failed"
        else -> "unsupported ${call.name}"
    }

    /** Accessibility window reads must run on the main thread, and a just-opened app can still be empty. */
    private fun readScreen(a11y: CtrlAccessibilityService): String {
        var feed = onMainFeed(a11y)
        repeat(ScreenFeedRetry.ATTEMPTS) {
            if (ScreenFeedRetry.usable(feed)) return feed.json
            Thread.sleep(ScreenFeedRetry.PAUSE_MS)
            feed = onMainFeed(a11y)
        }
        if (ScreenFeedRetry.usable(feed)) return feed.json
        val note = ScreenFeedRetry.note(feed)
        return if (note.isEmpty()) feed.json else feed.json + "\n" + note
    }

    private fun screenStatus(a11y: CtrlAccessibilityService): String {
        readScreen(a11y)
        val feed = CtrlApp.instance.runtime.feed
        if (ScreenFeedRetry.usable(feed)) {
            return "screen ready pkg=${feed.packageName} n=${feed.nodes.size}. Call phone_screen before tapping. Do not launch the app again."
        }
        return ScreenFeedRetry.note(feed)
    }

    private fun onMainFeed(a11y: CtrlAccessibilityService): dev.sevin.ctrl.a11y.FeedSnapshot {
        if (Looper.myLooper() == Looper.getMainLooper()) return a11y.currentFeed()
        val latch = CountDownLatch(1)
        var feed = CtrlApp.instance.runtime.feed
        Handler(Looper.getMainLooper()).post {
            feed = try {
                a11y.currentFeed()
            } catch (_: Exception) {
                CtrlApp.instance.runtime.feed
            } finally {
                latch.countDown()
            }
        }
        latch.await(15, TimeUnit.SECONDS)
        return feed
    }

    private fun waitFor(a11y: CtrlAccessibilityService, text: String, timeoutMs: Int): String {
        val deadline = System.currentTimeMillis() + timeoutMs.coerceIn(200, 20_000)
        while (System.currentTimeMillis() < deadline) {
            onMainFeed(a11y)
            if (a11y.feedContains(text)) return "found $text"
            Thread.sleep(200)
        }
        return "timed out waiting for $text"
    }

    private fun screenshot(): String {
        if (!CtrlApp.instance.runtime.settings.screenshotsEnabled) return "screenshot failed: screenshots disabled"
        return "screenshot requested"
    }

    private fun onMain(block: () -> String): String {
        if (Looper.myLooper() == Looper.getMainLooper()) return block()
        val latch = CountDownLatch(1)
        var result = "error"
        Handler(Looper.getMainLooper()).post {
            result = try {
                block()
            } catch (e: Exception) {
                "error: ${e.message}"
            } finally {
                latch.countDown()
            }
        }
        latch.await(15, TimeUnit.SECONDS)
        return result
    }

    private fun JSONObject.optIntOrNull(key: String): Int? =
        if (has(key) && !isNull(key)) optInt(key) else null
}
