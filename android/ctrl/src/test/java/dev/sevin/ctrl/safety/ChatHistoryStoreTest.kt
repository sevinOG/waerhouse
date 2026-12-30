package dev.sevin.ctrl.safety

import dev.sevin.ctrl.ChatMessage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class ChatHistoryStoreTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun persistsTextAndRestoresWithoutImages() {
        val file = tmp.newFile("chat.jsonl")
        val store = ChatHistoryStore(file)
        store.append(ChatMessage("user", "visually use Discord"))
        store.append(ChatMessage("assistant", "Opening Discord"))
        store.append(ChatMessage("system", "data:image/jpeg;base64,${"A".repeat(120)}"))

        val restored = ChatHistoryStore(file).load()
        assertEquals(3, restored.size)
        assertEquals("visually use Discord", restored[0].text)
        assertEquals("Opening Discord", restored[1].text)
        assertEquals("[image omitted]", restored[2].text)
        assertFalse(file.readText().contains("base64"))
    }

    @Test
    fun clearRemovesHistory() {
        val file = tmp.newFile("chat.jsonl")
        val store = ChatHistoryStore(file)
        store.append(ChatMessage("user", "hello"))
        store.clear()
        assertTrue(store.load().isEmpty())
    }
}
