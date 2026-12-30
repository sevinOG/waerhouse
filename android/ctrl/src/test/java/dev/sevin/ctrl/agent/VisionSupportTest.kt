package dev.sevin.ctrl.agent

import dev.sevin.ctrl.provider.ProviderId
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VisionSupportTest {
    @Test
    fun attachesJpegDataUrlToLastMessage() {
        val messages = JSONArray().put(JSONObject().put("role", "user").put("content", "see the screen"))
        VisionPayload.attach(messages, "abc123jpeg")
        assertTrue(VisionPayload.hasJpegDataUrl(messages))
        val content = messages.getJSONObject(0).getJSONArray("content")
        assertTrue(content.getJSONObject(1).getJSONObject("image_url").getString("url").contains("abc123jpeg"))
    }

    @Test
    fun grokVisionModelsAreRecognizedWhenCatalogIsEmpty() {
        assertTrue(VisionSupport.isVisionCapable(ProviderId.XAI, "grok-4", ""))
        assertTrue(VisionSupport.looksLikeVisionModel("grok-2-vision-1212"))
        assertFalse(VisionSupport.isVisionCapable(ProviderId.LOCAL, "local-gguf", ""))
        assertFalse(VisionSupport.looksLikeVisionModel("llama-3.1-8b-instant"))
    }
}
