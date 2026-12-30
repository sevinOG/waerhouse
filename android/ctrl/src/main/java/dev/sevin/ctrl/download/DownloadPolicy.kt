package dev.sevin.ctrl.download

object DownloadPolicy {
    const val CONFIRM_BYTES = 2L * 1024L * 1024L * 1024L

    fun needsConfirm(bytes: Long): Boolean = bytes > CONFIRM_BYTES
}
