package dev.sevin.ctrl.agent

import dev.sevin.ctrl.a11y.FeedSnapshot

object GraceSteps {
    const val MAX_GRACE = 3

    fun allow(countedSteps: Int, maxSteps: Int, graceUsed: Int, feed: FeedSnapshot): Boolean {
        if (countedSteps < maxSteps) return true
        if (graceUsed >= MAX_GRACE) return false
        return ConfirmDialog.present(feed)
    }
}
