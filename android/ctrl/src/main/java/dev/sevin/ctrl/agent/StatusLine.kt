package dev.sevin.ctrl.agent

object StatusLine {
    fun render(
        progress: String,
        provider: String,
        accessibility: String,
        overlay: String,
        autoApprove: Boolean,
    ): String {
        val auto = if (autoApprove) " · auto" else ""
        return "$progress · $provider · $accessibility · $overlay$auto"
    }
}
