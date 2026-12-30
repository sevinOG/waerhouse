package dev.sevin.ctrl.provider

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ProviderParsersTest {
    @Test
    fun tailscaleHttpUrlsAreAccepted() {
        assertTrue(ProviderParsers.isAllowedBackendUrl("http://100.64.12.34:8080/v1"))
        assertTrue(ProviderParsers.isAllowedBackendUrl("http://desk.tailnet.ts.net:8080"))
        assertTrue(ProviderParsers.isAllowedBackendUrl("https://api.grok.com/v1"))
        assertFalse(ProviderParsers.isAllowedBackendUrl("ftp://100.64.1.1"))
        assertTrue(ProviderParsers.isTailscaleHost("100.101.102.103"))
        assertTrue(ProviderParsers.isTailscaleHost("waer.tailnet.ts.net"))
        assertFalse(ProviderParsers.isTailscaleHost("192.168.1.9"))
    }

    @Test
    fun cloudProvidersRequireKeysAndWaerhouseRequiresUrl() {
        assertEquals(
            "Enter an API key",
            ProviderParsers.validateConfig(ProviderConfig(ProviderId.XAI)),
        )
        assertEquals(
            "Connect this phone to your Waerhouse PC first",
            ProviderParsers.validateConfig(ProviderConfig(ProviderId.WAERHOUSE)),
        )
        assertEquals(
            "Download or import a GGUF",
            ProviderParsers.validateConfig(ProviderConfig(ProviderId.LOCAL)),
        )
        assertEquals(
            null,
            ProviderParsers.validateConfig(
                ProviderConfig(ProviderId.WAERHOUSE, baseUrl = "http://100.64.0.8:8080/v1"),
            ),
        )
    }

    @Test
    fun openRouterPublicModelListIsNotAKeyCheck() {
        val catalog = """{"data":[{"id":"openai/gpt-4","name":"GPT-4"}]}"""
        assertTrue(ProviderParsers.looksLikePublicModelCatalog(catalog))
        val rejected = ProviderParsers.parseKeyCheck(ProviderId.OPENROUTER, 200, catalog)
        assertFalse(rejected.ok)
        val accepted = ProviderParsers.parseKeyCheck(
            ProviderId.OPENROUTER,
            200,
            """{"data":{"label":"ctrl","usage":1.2,"limit":10}}""",
        )
        assertTrue(accepted.ok)
        val denied = ProviderParsers.parseKeyCheck(ProviderId.OPENROUTER, 401, """{"error":{"code":401}}""")
        assertFalse(denied.ok)
    }

    @Test
    fun authenticatedModelListsCountForXaiGroqAndMeta() {
        val body = """{"data":[{"id":"grok-4.7"}]}"""
        assertTrue(ProviderParsers.parseKeyCheck(ProviderId.XAI, 200, body).ok)
        assertTrue(ProviderParsers.parseKeyCheck(ProviderId.GROQ, 200, body).ok)
        assertTrue(ProviderParsers.parseKeyCheck(ProviderId.META, 200, body).ok)
        assertFalse(ProviderParsers.parseKeyCheck(ProviderId.XAI, 401, """{"error":"no"}""").ok)
    }

    @Test
    fun visionIsTakenFromProviderReportedModalities() {
        val openRouter = """
            {"data":[
              {"id":"text-only","architecture":{"input_modalities":["text"],"modality":"text->text"}},
              {"id":"vision-model","architecture":{"input_modalities":["text","image"],"modality":"text+image->text"}}
            ]}
        """.trimIndent()
        val models = ProviderParsers.parseModels(ProviderId.OPENROUTER, openRouter)
        assertFalse(models.first { it.id == "text-only" }.vision)
        assertTrue(models.first { it.id == "vision-model" }.vision)

        val groq = """{"data":[{"id":"qwen","input_modalities":["text","image"],"output_modalities":["text"]}]}"""
        assertTrue(ProviderParsers.parseModels(ProviderId.GROQ, groq).single().vision)

        val xai = """{"models":[{"id":"latest","input_modalities":["text","image"],"output_modalities":["text"]}]}"""
        assertTrue(ProviderParsers.parseModels(ProviderId.XAI, xai).single().vision)

        val meta = """{"data":[{"id":"muse-spark-1.3","object":"model","owned_by":"meta"}]}"""
        assertFalse(ProviderParsers.parseModels(ProviderId.META, meta).single().vision)
    }

    @Test
    fun phoneControlUrlsStayOnTheMobileServer() {
        val origin = "http://100.64.0.8:7488"
        assertTrue(ProviderEndpoints.usesPhoneControl(origin))
        assertEquals(
            "http://100.64.0.8:7488/api/v1/phone-control/models",
            ProviderEndpoints.modelsUrl(ProviderConfig(ProviderId.WAERHOUSE, baseUrl = origin)),
        )
        assertEquals(
            "http://100.64.0.8:7488/api/v1/phone-control/chat",
            ProviderEndpoints.chatUrl(ProviderConfig(ProviderId.WAERHOUSE, baseUrl = origin)),
        )
        val llama = "http://100.64.0.8:8080/v1"
        assertFalse(ProviderEndpoints.usesPhoneControl(llama))
        assertEquals(
            "http://100.64.0.8:8080/v1/chat/completions",
            ProviderEndpoints.chatUrl(ProviderConfig(ProviderId.WAERHOUSE, baseUrl = llama)),
        )
    }

    @Test
    fun waerhouseOptionalKeySucceedsWhenServerAnswers() {
        val ok = ProviderParsers.parseKeyCheck(ProviderId.WAERHOUSE, 200, """{"data":[]}""")
        assertTrue(ok.ok)
        val noModels = ProviderParsers.parseKeyCheck(ProviderId.WAERHOUSE, 404, "missing")
        assertTrue(noModels.ok)
        val badKey = ProviderParsers.parseKeyCheck(ProviderId.WAERHOUSE, 401, "no")
        assertFalse(badKey.ok)
    }
}
