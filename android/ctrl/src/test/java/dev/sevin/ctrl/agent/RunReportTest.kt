package dev.sevin.ctrl.agent

import org.junit.Assert.assertTrue
import org.junit.Test

class RunReportTest {
    @Test
    fun rendersStepsRetriesFailuresSlowAndRecoveries() {
        val report = RunReport()
        report.countStep()
        report.countStep()
        report.retry("failed parse")
        report.failure("tap 3 -> tap failed")
        report.slow("open Chrome 4200ms")
        report.recovery("SystemUI-only feed; sending BACK then HOME")
        val text = report.render("stopped: max steps", "still on launcher")
        assertTrue(text.contains("steps used: 2"))
        assertTrue(text.contains("retries: 1"))
        assertTrue(text.contains("tap failed"))
        assertTrue(text.contains("4200ms"))
        assertTrue(text.contains("SystemUI-only"))
        assertTrue(text.contains("stuck: still on launcher"))
    }
}
