package dev.sevin.ctrl.shizuku

/**
 * Optional future shell backend. CTRL v0.1 does not talk to Shizuku.
 * A later implementation can run `input`, `am`, and `pm` with shell identity
 * when the user has Shizuku installed and authorized.
 */
interface ShizukuShellBackend {
    val available: Boolean
    suspend fun tap(x: Int, y: Int): Boolean
    suspend fun swipe(x1: Int, y1: Int, x2: Int, y2: Int, durationMs: Int): Boolean
    suspend fun typeText(text: String): Boolean
    suspend fun keyevent(code: Int): Boolean
    suspend fun startPackage(packageName: String): Boolean
}

class NoOpShizukuShellBackend : ShizukuShellBackend {
    override val available: Boolean = false
    override suspend fun tap(x: Int, y: Int): Boolean = false
    override suspend fun swipe(x1: Int, y1: Int, x2: Int, y2: Int, durationMs: Int): Boolean = false
    override suspend fun typeText(text: String): Boolean = false
    override suspend fun keyevent(code: Int): Boolean = false
    override suspend fun startPackage(packageName: String): Boolean = false
}
