package dev.sevin.ctrl.agent

import dev.sevin.ctrl.a11y.Bounds
import dev.sevin.ctrl.a11y.ChromeFeed
import dev.sevin.ctrl.a11y.FeedSnapshot
import dev.sevin.ctrl.a11y.IndexedNode
import dev.sevin.ctrl.a11y.TapReport
import dev.sevin.ctrl.capture.ScreenshotCapture
import dev.sevin.ctrl.download.DownloadPolicy
import dev.sevin.ctrl.overlay.OverlayHit
import dev.sevin.ctrl.overlay.OverlayRect
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class Release016Test {
    @Test
    fun loopGuardIgnoresScreenshotsAndTripsOnSameActionAndFeed() {
        val guard = LoopGuard()
        assertFalse(guard.observe("screenshot", "screenshot captured and attached to the next request", "feed-a"))
        assertFalse(guard.observe("screenshot", "screenshot captured and attached to the next request", "feed-a"))
        assertFalse(guard.observe("tap:2:null:null:false", "ok", "feed-a"))
        assertTrue(guard.observe("tap:2:null:null:false", "ok", "feed-a"))
    }

    @Test
    fun parserReadsHighLevelToolsAndBatch() {
        val turn = ToolCallParser.parseContent(
            """[{"tool":"open_url","url":"https://huggingface.co/org/repo"},{"tool":"download_url","url":"https://huggingface.co/org/repo/resolve/main/m.gguf","filename":"m.gguf"},{"tool":"launch_app","target":"Chrome"},{"tool":"scroll_to","text":"Download"},{"tool":"wait_for","text":"Download","timeout":4000}]""",
        )
        assertEquals(5, turn.calls.size)
        assertTrue(turn.calls[0] is ToolCall.OpenUrl)
        assertTrue(turn.calls[1] is ToolCall.DownloadUrl)
        assertTrue(turn.calls[2] is ToolCall.LaunchApp)
        assertTrue(turn.calls[3] is ToolCall.ScrollTo)
        assertTrue(turn.calls[4] is ToolCall.WaitFor)
        assertEquals(5, BatchActions.take(turn.calls + ToolCall.Wait(10)).size)
        assertTrue(BatchActions.countsAsStep(listOf(ToolCall.Wait(10), ToolCall.OpenUrl("https://x"))))
    }

    @Test
    fun huggingFaceLinksResolveToDownloadUrls() {
        assertEquals(
            "https://huggingface.co/api/models/org/repo",
            HfLinks.apiUrl("org/repo"),
        )
        assertEquals(
            "https://huggingface.co/org/repo/resolve/main/model.gguf",
            HfResolver.downloadUrl("https://huggingface.co/org/repo", "model.gguf"),
        )
        val picked = HfResolver.pickSibling(
            """{"siblings":[{"rfilename":"README.md"},{"rfilename":"model-q4.gguf"}]}""",
            "",
        )
        assertEquals("model-q4.gguf", picked)
    }

    @Test
    fun downloadsNeedConfirmOnlyAboveTwoGigabytes() {
        assertFalse(DownloadPolicy.needsConfirm(2L * 1024L * 1024L * 1024L))
        assertTrue(DownloadPolicy.needsConfirm(2L * 1024L * 1024L * 1024L + 1))
        val small = RiskyActionClassifier.classify(
            ToolCall.DownloadUrl("https://example.com/a.gguf", "a.gguf"),
            null,
            50_000_000,
        )
        assertFalse(small.requiresConfirm)
        val big = RiskyActionClassifier.classify(
            ToolCall.DownloadUrl("https://example.com/a.gguf", "a.gguf"),
            null,
            DownloadPolicy.CONFIRM_BYTES + 5,
        )
        assertTrue(big.requiresConfirm)
        assertEquals(RiskKind.DOWNLOAD, big.kind)
    }

    @Test
    fun autoApproveSkipsConfirmsButNeverPasswordsOrPaymentsWithoutTheSecondToggle() {
        assertTrue(AutoApprove.shouldSkipConfirm(RiskKind.SEND, true, false))
        assertTrue(AutoApprove.shouldSkipConfirm(RiskKind.DOWNLOAD, true, false))
        assertFalse(AutoApprove.shouldSkipConfirm(RiskKind.PAY, true, false))
        assertTrue(AutoApprove.shouldSkipConfirm(RiskKind.PAY, true, true))
        assertFalse(AutoApprove.shouldSkipConfirm(RiskKind.PASSWORD, true, true))
        assertFalse(AutoApprove.shouldSkipConfirm(RiskKind.SEND, false, true))
    }

    @Test
    fun graceStepsContinueOnlyForConfirmDialogs() {
        val confirm = feedWith("Download", clickable = true)
        val plain = feedWith("Inbox", clickable = true)
        assertTrue(GraceSteps.allow(40, 40, 0, confirm))
        assertFalse(GraceSteps.allow(40, 40, 3, confirm))
        assertFalse(GraceSteps.allow(40, 40, 0, plain))
        assertTrue(ConfirmDialog.present(confirm))
    }

    @Test
    fun chromeFeedAsksForRefreshWhenSparse() {
        val sparse = FeedSnapshot("com.android.chrome", "{}", emptyList(), 0, false)
        assertTrue(ChromeFeed.needsRefresh(sparse, 6))
        assertTrue(TapReport.stale(113).contains("stale index"))
        assertTrue(TapReport.notClickableBounds(113).contains("not clickable"))
    }

    @Test
    fun windowCaptureAndOverlayHitHelpers() {
        assertTrue(ScreenshotCapture.useWindowCapture(34, 7))
        assertFalse(ScreenshotCapture.useWindowCapture(33, 7))
        assertEquals(3000L, ScreenshotCapture.A11Y_TIMEOUT_MS)
        val panel = OverlayRect(10, 10, 200, 300)
        assertTrue(OverlayHit.covers(panel, 20, 20))
        assertFalse(OverlayHit.covers(panel, 400, 20))
        assertTrue(OverlayHit.segmentHits(panel, 0, 20, 40, 20))
    }

    @Test
    fun statusLineShowsAutoWhenEnabled() {
        val line = StatusLine.render("Idle", "xAI", "accessibility on", "overlay on", true)
        assertTrue(line.contains("auto"))
        assertFalse(StatusLine.render("Idle", "xAI", "accessibility on", "overlay on", false).contains("auto"))
    }

    private fun feedWith(label: String, clickable: Boolean) = FeedSnapshot(
        packageName = "com.android.chrome",
        json = "{}",
        nodes = listOf(
            IndexedNode(
                index = 1,
                className = "Button",
                text = label,
                contentDescription = null,
                viewId = null,
                bounds = Bounds(0, 0, 10, 10),
                clickable = clickable,
                editable = false,
                scrollable = false,
                checked = null,
                focused = false,
                password = false,
            ),
        ),
        meaningfulCount = 1,
        truncated = false,
    )
}
