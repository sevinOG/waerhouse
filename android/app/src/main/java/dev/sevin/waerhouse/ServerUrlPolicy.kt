package dev.sevin.waerhouse

import java.net.URI

/**
 * Cleartext is only offered for the Waerhouse tailnet.
 *
 * Android's network security config can name a hostname or one IP literal.
 * It cannot name the Tailscale CGNAT block, so this policy is what decides
 * whether a URL may be saved, opened, or fetched:
 *
 *  * any host equal to `ts.net` or ending in `.ts.net`
 *  * an IPv4 address inside 100.64.0.0/10
 *
 * Debug builds also accept the emulator loopback addresses so CI can point
 * the shell at a stub server. Release builds do not.
 */
object ServerUrlPolicy {
    const val DEFAULT_PORT = 7488

    /** First run starts with an empty address; the field's hint shows the expected form. */
    const val DEFAULT_URL = ""

    fun normalizeServer(raw: String, allowLocalTestHosts: Boolean): String? {
        val parsed = parse(raw, allowLocalTestHosts) ?: return null
        if (parsed.scheme != "http" && parsed.scheme != "https") return null
        return origin(parsed)
    }

    /** True when [url] may load inside the shell (any path on an allowed host). */
    fun navigationAllowed(url: String, allowLocalTestHosts: Boolean): Boolean {
        val parsed = parse(url, allowLocalTestHosts) ?: return false
        return when (parsed.scheme) {
            "http", "https", "ws", "wss" -> true
            "data", "blob", "about" -> true
            else -> false
        }
    }

    fun hostAllowed(host: String, allowLocalTestHosts: Boolean): Boolean {
        val normalized = host.trim().trimEnd('.').lowercase()
        if (normalized.isEmpty() || normalized.contains('/')) return false
        if (normalized == "ts.net" || normalized.endsWith(".ts.net")) return true
        if (isTailscaleCgnat(normalized)) return true
        if (allowLocalTestHosts && normalized in LOCAL_TEST_HOSTS) return true
        return false
    }

    fun isTailscaleCgnat(host: String): Boolean {
        val parts = parseIpv4(host) ?: return false
        return parts[0] == 100 && parts[1] in 64..127
    }

    private fun parse(raw: String, allowLocalTestHosts: Boolean): Parsed? {
        val trimmed = raw.trim()
        if (trimmed.isEmpty() || trimmed.any { it.isWhitespace() }) return null
        val withScheme = if ("://" in trimmed) trimmed else "http://$trimmed"
        val uri = try {
            URI(withScheme)
        } catch (_: Exception) {
            return null
        }
        if (uri.userInfo != null) return null
        val scheme = uri.scheme?.lowercase() ?: return null
        if (scheme == "data" || scheme == "blob" || scheme == "about") {
            return Parsed(scheme, "", -1, "")
        }
        if (scheme != "http" && scheme != "https" && scheme != "ws" && scheme != "wss") {
            return null
        }
        val host = uri.host?.trim()?.trimEnd('.')?.lowercase() ?: return null
        if (!hostAllowed(host, allowLocalTestHosts)) return null
        val port = when {
            uri.port > 0 -> uri.port
            scheme == "https" || scheme == "wss" -> 443
            else -> DEFAULT_PORT
        }
        if (port !in 1..65535) return null
        return Parsed(scheme, host, port, uri.rawPath ?: "")
    }

    private fun origin(parsed: Parsed): String {
        val scheme = if (parsed.scheme == "ws") "http" else if (parsed.scheme == "wss") "https" else parsed.scheme
        return "$scheme://${parsed.host}:${parsed.port}"
    }

    private fun parseIpv4(host: String): IntArray? {
        val parts = host.split('.')
        if (parts.size != 4) return null
        val nums = IntArray(4)
        for (i in 0..3) {
            val part = parts[i]
            if (part.isEmpty() || part.length > 3) return null
            if (part.length > 1 && part[0] == '0') return null
            if (part.any { it !in '0'..'9' }) return null
            val value = part.toIntOrNull() ?: return null
            if (value !in 0..255) return null
            nums[i] = value
        }
        return nums
    }

    private data class Parsed(
        val scheme: String,
        val host: String,
        val port: Int,
        val path: String,
    )

    private val LOCAL_TEST_HOSTS = setOf("127.0.0.1", "localhost", "10.0.2.2")
}
