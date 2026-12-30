package dev.sevin.ctrl.inference

import java.net.HttpURLConnection
import java.net.URL

/** Reachability check for the Waerhouse PC. Timeout is about 3 seconds. */
object ServerHealth {
    const val TIMEOUT_MS = 3000

    fun reachable(origin: String, timeoutMs: Int = TIMEOUT_MS): Boolean {
        val base = origin.trim().trimEnd('/')
        if (base.isEmpty()) return false
        var connection: HttpURLConnection? = null
        return try {
            connection = (URL("$base/api/v1/health").openConnection() as HttpURLConnection).apply {
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                requestMethod = "GET"
                instanceFollowRedirects = false
            }
            val code = connection.responseCode
            if (code != 200) return false
            val body = connection.inputStream.bufferedReader().use { it.readText() }
            body.contains("\"ok\"") && body.contains("true")
        } catch (_: Exception) {
            false
        } finally {
            connection?.disconnect()
        }
    }
}
