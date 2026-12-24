package dev.sevin.waerhouse

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ServerUrlPolicyTest {
    @Test
    fun acceptsTailnetHostAndAddsTheDefaultPort() {
        assertEquals(
            "http://my-pc.example-tailnet.ts.net:7488",
            ServerUrlPolicy.normalizeServer("my-pc.example-tailnet.ts.net", false),
        )
        assertEquals(
            "http://my-pc.example-tailnet.ts.net:7488",
            ServerUrlPolicy.normalizeServer("http://MY-PC.EXAMPLE-TAILNET.TS.NET:7488/", false),
        )
    }

    @Test
    fun acceptsTheKnownAddressAndTheCgnatRange() {
        assertTrue(ServerUrlPolicy.isTailscaleCgnat("100.64.0.0"))
        assertTrue(ServerUrlPolicy.isTailscaleCgnat("100.127.255.255"))
        assertTrue(ServerUrlPolicy.isTailscaleCgnat("100.100.20.30"))
        assertEquals(
            "http://100.64.0.1:7488",
            ServerUrlPolicy.normalizeServer("http://100.64.0.1", false),
        )
        assertEquals(
            "http://100.127.255.255:9",
            ServerUrlPolicy.normalizeServer("http://100.127.255.255:9", false),
        )
    }

    @Test
    fun rejectsPublicHostsAndAddressesOutsideTheRange() {
        assertNull(ServerUrlPolicy.normalizeServer("http://example.com:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://evil.ts.net.example.com", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://8.8.8.8:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://100.63.255.255:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://100.128.0.1:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://101.64.0.1:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://100.064.0.1:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://user:pass@100.100.20.30:7488", false))
        assertNull(ServerUrlPolicy.normalizeServer("javascript:alert(1)", false))
        assertNull(ServerUrlPolicy.normalizeServer("file:///etc/passwd", false))
        assertFalse(ServerUrlPolicy.navigationAllowed("http://example.com/app", false))
        assertFalse(ServerUrlPolicy.navigationAllowed("ws://8.8.8.8/api/v1/stream", false))
    }

    @Test
    fun acceptsAnyTsNetHostAndHttpsOnTheTailnet() {
        assertEquals(
            "https://phone.example-tailnet.ts.net:443",
            ServerUrlPolicy.normalizeServer("https://phone.example-tailnet.ts.net", false),
        )
        assertTrue(
            ServerUrlPolicy.navigationAllowed(
                "ws://my-pc.example-tailnet.ts.net:7488/api/v1/stream",
                false,
            ),
        )
        assertTrue(ServerUrlPolicy.navigationAllowed("https://foo.ts.net/chat", false))
    }

    @Test
    fun localTestHostsAreDebugOnly() {
        assertNull(ServerUrlPolicy.normalizeServer("http://127.0.0.1:8765", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://10.0.2.2:8765", false))
        assertNull(ServerUrlPolicy.normalizeServer("http://localhost:8765", false))
        assertEquals(
            "http://127.0.0.1:8765",
            ServerUrlPolicy.normalizeServer("http://127.0.0.1:8765", true),
        )
        assertTrue(ServerUrlPolicy.navigationAllowed("http://10.0.2.2:8765/", true))
        assertFalse(ServerUrlPolicy.navigationAllowed("http://10.0.2.2:8765/", false))
    }
}
