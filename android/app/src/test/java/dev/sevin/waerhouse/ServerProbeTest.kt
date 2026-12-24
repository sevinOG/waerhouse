package dev.sevin.waerhouse

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ServerProbeTest {
    @Test
    fun parsesHealth() {
        val health = HealthStatusParser.parse("""{"ok":true,"version":"1.2.3"}""")
        assertTrue(health.ok)
        assertEquals("1.2.3", health.version)
        assertFalse(HealthStatusParser.parse("""{"ok":false}""").ok)
        assertTrue(HealthStatusParser.parse("{ \"ok\" : true }").ok)
        assertFalse(HealthStatusParser.parse("nope").ok)
    }

    @Test
    fun placeholderIsNotARealPage() {
        assertTrue(PageClassifier.isPlaceholder("application/json", """{"ok":true}"""))
        assertTrue(PageClassifier.isPlaceholder("text/plain", "mobile web is not installed"))
        assertTrue(PageClassifier.isPlaceholder("text/html", "<html><body>placeholder page</body></html>"))
        assertTrue(PageClassifier.isPlaceholder("text/html", "<p>The web app isn't installed yet.</p>"))
        assertTrue(PageClassifier.isPlaceholder("text/html", ""))
        assertTrue(PageClassifier.isPlaceholder("", "<html><body><p>Hi</p></body></html>"))
    }

    @Test
    fun anAppShellIsNotAPlaceholder() {
        val app = """
            <!DOCTYPE html>
            <html><head><title>Waerhouse</title></head>
            <body>
            <input placeholder="Message">
            <div id="app"></div>
            <script src="/app.js"></script>
            </body></html>
        """.trimIndent()
        assertFalse(PageClassifier.isPlaceholder("text/html; charset=utf-8", app))
    }

    @Test
    fun probeClassifiesHealthAndPage() {
        val web = """<html><body><div id="root"></div><script src="/app.js"></script></body></html>"""
        assertEquals(
            PageKind.WEB,
            ServerProbe.probe("http://host:7488", fake(health = true, pageCode = 200, pageType = "text/html", page = web)).kind,
        )
        assertEquals(
            PageKind.PLACEHOLDER,
            ServerProbe.probe(
                "http://host:7488",
                fake(health = true, pageCode = 200, pageType = "text/plain", page = "placeholder"),
            ).kind,
        )
        assertEquals(
            PageKind.PLACEHOLDER,
            ServerProbe.probe("http://host:7488", fake(health = true, pageCode = 404, pageType = "text/html", page = "missing")).kind,
        )
        assertEquals(
            PageKind.OFFLINE,
            ServerProbe.probe("http://host:7488", fake(health = false, pageCode = 200, pageType = "text/html", page = web)).kind,
        )
        assertEquals(
            PageKind.OFFLINE,
            ServerProbe.probe("http://host:7488") { null }.kind,
        )
    }

    private fun fake(health: Boolean, pageCode: Int, pageType: String, page: String): PageFetcher {
        return PageFetcher { url ->
            when {
                url.endsWith("/api/v1/health") -> {
                    val body = if (health) """{"ok":true,"version":"stub"}""" else """{"ok":false}"""
                    FetchedPage(if (health) 200 else 503, "application/json", body)
                }
                else -> FetchedPage(pageCode, pageType, page)
            }
        }
    }
}
