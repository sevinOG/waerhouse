package dev.sevin.waerhouse

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

data class HealthStatus(val ok: Boolean, val version: String?)

enum class PageKind {
    WEB,
    PLACEHOLDER,
    OFFLINE,
}

data class ProbeResult(val kind: PageKind, val detail: String)

fun interface PageFetcher {
    fun get(url: String): FetchedPage?
}

data class FetchedPage(val code: Int, val contentType: String, val body: String)

object HealthStatusParser {
    private val okPattern = Regex(""""ok"\s*:\s*true""")
    private val versionPattern = Regex(""""version"\s*:\s*"([^"]*)"""")

    fun parse(body: String): HealthStatus {
        val ok = okPattern.containsMatchIn(body)
        val version = versionPattern.find(body)?.groupValues?.getOrNull(1)?.takeIf { it.isNotEmpty() }
        return HealthStatus(ok, version)
    }
}

object PageClassifier {
    private val clearPhrases = listOf(
        "web app isn't installed",
        "web app is not installed",
        "web app isnt installed",
        "mobile web isn't installed",
        "mobile web is not installed",
        "waerhouse-mobile-placeholder",
        "placeholder page",
    )

    fun isPlaceholder(contentType: String, body: String): Boolean {
        val type = contentType.substringBefore(';').trim().lowercase()
        val trimmed = body.trim()
        if (trimmed.isEmpty()) return true
        if (type.isNotEmpty() && !isHtml(type)) return true
        val lower = trimmed.lowercase()
        if (trimmed.length < 4000 && clearPhrases.any { it in lower }) return true
        val hasAppShell = "<script" in lower ||
            "id=\"app\"" in lower ||
            "id=\"root\"" in lower ||
            "id='app'" in lower ||
            "id='root'" in lower
        if (hasAppShell) return false
        if ("placeholder" in lower && trimmed.length < 4000) return true
        val visible = trimmed.replace(Regex("<[^>]*>"), " ").replace(Regex("\\s+"), " ").trim()
        return visible.length < 400
    }

    private fun isHtml(type: String): Boolean {
        return type == "text/html" || type == "application/xhtml+xml" || type.endsWith("+html") || type.endsWith("/html")
    }
}

object ServerProbe {
    fun probe(origin: String, fetcher: PageFetcher): ProbeResult {
        val health = fetcher.get(join(origin, "/api/v1/health"))
            ?: return ProbeResult(PageKind.OFFLINE, "health unreachable")
        if (health.code != 200 || !HealthStatusParser.parse(health.body).ok) {
            return ProbeResult(PageKind.OFFLINE, "health ${health.code}")
        }
        val page = fetcher.get(join(origin, "/"))
            ?: return ProbeResult(PageKind.OFFLINE, "page unreachable")
        if (page.code == 404 || PageClassifier.isPlaceholder(page.contentType, page.body)) {
            return ProbeResult(PageKind.PLACEHOLDER, "page ${page.code}")
        }
        if (page.code != 200) {
            return ProbeResult(PageKind.OFFLINE, "page ${page.code}")
        }
        return ProbeResult(PageKind.WEB, HealthStatusParser.parse(health.body).version.orEmpty())
    }

    private fun join(origin: String, path: String): String {
        return origin.trimEnd('/') + path
    }
}

class HttpPageFetcher(
    private val allowLocalTestHosts: Boolean,
    private val userAgent: String,
    private val timeoutMs: Int = 12_000,
) : PageFetcher {
    override fun get(url: String): FetchedPage? {
        if (!ServerUrlPolicy.navigationAllowed(url, allowLocalTestHosts)) return null
        var current = url
        repeat(4) { _ ->
            val connection = try {
                (URL(current).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = timeoutMs
                    readTimeout = timeoutMs
                    requestMethod = "GET"
                    setRequestProperty("Accept", "*/*")
                    setRequestProperty("User-Agent", userAgent)
                }
            } catch (_: Exception) {
                return null
            }
            try {
                val code = connection.responseCode
                if (code in 300..399) {
                    val location = connection.getHeaderField("Location") ?: return null
                    val next = URL(URL(current), location).toString()
                    if (!ServerUrlPolicy.navigationAllowed(next, allowLocalTestHosts)) return null
                    current = next
                    return@repeat
                }
                val stream = if (code >= 400) connection.errorStream else connection.inputStream
                val body = stream?.let { readLimited(it) }.orEmpty()
                return FetchedPage(code, connection.contentType.orEmpty(), body)
            } catch (_: Exception) {
                return null
            } finally {
                connection.disconnect()
            }
        }
        return null
    }

    private fun readLimited(stream: InputStream, limit: Int = 65_536): String {
        val buffer = ByteArray(8_192)
        val out = ByteArrayOutputStream()
        var total = 0
        while (total < limit) {
            val count = stream.read(buffer, 0, minOf(buffer.size, limit - total))
            if (count < 0) break
            out.write(buffer, 0, count)
            total += count
        }
        return out.toString(Charsets.UTF_8.name())
    }
}
