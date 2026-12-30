package dev.sevin.ctrl.agent

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class StepAccountingTest {
    @Test
    fun waitsDoNotCountAsSteps() {
        assertFalse(StepAccounting.countsAsStep(ToolCall.Wait(500)))
        assertTrue(StepAccounting.countsAsStep(ToolCall.Tap(index = 1)))
        assertTrue(StepAccounting.countsAsStep(ToolCall.OpenApp("Chrome")))
        assertFalse(StepAccounting.countsAsStep(ToolCall.WaitFor("Download")))
        assertTrue(StepAccounting.countsAsStep(ToolCall.DownloadUrl("https://x/a.gguf")))
    }

    @Test
    fun failedJsonParseIsDetected() {
        assertTrue(StepAccounting.isFailedParse(ParsedTurn("{\"tool\":\"tap\"", emptyList())))
        assertTrue(StepAccounting.isFailedParse(ParsedTurn("", emptyList(), parseError = "bad json")))
        assertFalse(StepAccounting.isFailedParse(ParsedTurn("Chrome is open.", emptyList())))
        assertFalse(StepAccounting.isFailedParse(ParsedTurn("", listOf(ToolCall.Done("ok")))))
    }
}
