package dev.sevin.ctrl.inference

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.File

class GgufFilesTest {
    @Test
    fun magicAcceptsGgufAndRejectsOtherBytes() {
        assertTrue(GgufFiles.looksLikeGguf(byteArrayOf(0x47, 0x47, 0x55, 0x46)))
        assertFalse(GgufFiles.looksLikeGguf(byteArrayOf(0x00, 0x47, 0x55, 0x46)))
        assertFalse(GgufFiles.looksLikeGguf(byteArrayOf(0x47, 0x47)))
    }

    @Test
    fun sanitizeKeepsAGgufName() {
        assertEquals("Qwen_3.gguf", GgufFiles.sanitizeDisplayName("Qwen 3.gguf"))
        assertEquals("model.gguf", GgufFiles.sanitizeDisplayName("model"))
        assertEquals("imported.gguf", GgufFiles.sanitizeDisplayName("///"))
    }

    @Test
    fun copyWritesPartThenRenamesAndRejectsNonGguf() {
        val dir = File.createTempFile("gguf", "dir").apply {
            delete()
            mkdirs()
        }
        val dest = File(dir, "ok.gguf")
        val good = byteArrayOf(0x47, 0x47, 0x55, 0x46, 1, 2, 3)
        GgufFiles.copyStream(ByteArrayInputStream(good), dest)
        assertTrue(dest.isFile)
        assertFalse(File(dir, "ok.gguf.part").exists())
        assertTrue(GgufFiles.looksLikeGguf(dest))

        val bad = File(dir, "bad.gguf")
        try {
            GgufFiles.copyStream(ByteArrayInputStream(byteArrayOf(1, 2, 3, 4)), bad)
            throw AssertionError("expected non-GGUF rejection")
        } catch (error: IllegalStateException) {
            assertEquals(GgufFiles.NOT_GGUF, error.message)
        }
        assertFalse(bad.exists())
        dir.deleteRecursively()
    }
}
