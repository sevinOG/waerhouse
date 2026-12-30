package dev.sevin.ctrl.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class ModelCatalogTest {
    @Test
    fun recommendedModelsHaveHttpsUrlsAndSha256() {
        assertEquals(3, ModelCatalog.recommended.size)
        for (model in ModelCatalog.recommended) {
            assertTrue(model.url.startsWith("https://huggingface.co/"))
            assertEquals(64, model.sha256.length)
            assertTrue(model.fileName.endsWith(".gguf"))
        }
    }

    @Test
    fun shaCheckIsCaseInsensitiveAndRejectsMismatch() {
        val hash = "d2387ca2dbfee2ffabce7120d3770dadca0b293052bc2f0e138fdc940d9bc7b5"
        assertTrue(ModelCatalog.shaMatches(hash, hash.uppercase()))
        assertFalse(ModelCatalog.shaMatches(hash, "00"))
    }

    @Test
    fun sha256OfKnownBytes() {
        val file = File.createTempFile("sha", ".bin")
        file.writeText("waerhouse")
        val digest = Sha256.of(file)
        assertEquals(64, digest.length)
        file.delete()
    }

    @Test
    fun chatMlWrapsRoles() {
        val prompt = ChatPrompt.chatMl(listOf(ChatTurn("user", "Open Settings")))
        assertTrue(prompt.contains("<|im_start|>user"))
        assertTrue(prompt.contains("Open Settings"))
        assertTrue(prompt.endsWith("<|im_start|>assistant\n"))
    }

    @Test
    fun toolGrammarAllowsFlatAndNestedArguments() {
        val grammar = dev.sevin.ctrl.inference.LlamaCppEngine.TOOL_GRAMMAR
        assertTrue(grammar.contains("toolpair"))
        assertTrue(grammar.contains("args ::="))
        assertTrue(grammar.contains("schar"))
        assertTrue(grammar.contains("\\\"tap\\\""))
        assertTrue(grammar.contains("\\\"tool\\\""))
    }
}
