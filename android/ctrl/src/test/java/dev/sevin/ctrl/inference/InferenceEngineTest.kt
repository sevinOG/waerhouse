package dev.sevin.ctrl.inference

import dev.sevin.ctrl.agent.ToolCall
import dev.sevin.ctrl.agent.ToolCallParser
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class InferenceEngineTest {
    @Test
    fun fakeEngineLoadsGeneratesAndUnloads() = runTest {
        val engine = FakeInferenceEngine()
        engine.load(EngineLoadConfig("/tmp/model.gguf", contextSize = 1024, threads = 2, gpuLayers = 0))
        assertTrue(engine.isLoaded)
        val events = mutableListOf<GenerateEvent>()
        engine.generate(
            GenerateRequest(
                messages = listOf(ChatTurn("user", "tap send")),
                grammar = LlamaCppEngine.TOOL_GRAMMAR,
            ),
        ) { events += it }
        assertTrue(events.any { it is GenerateEvent.Completed })
        val text = (events.last { it is GenerateEvent.Completed } as GenerateEvent.Completed).text
        val parsed = ToolCallParser.parseContent(text)
        assertTrue(parsed.calls.single() is ToolCall.Done)
        assertEquals(1024, engine.stats().contextSize)
        engine.unload()
        assertFalse(engine.isLoaded)
        assertEquals(1, engine.unloadCount)
    }

    @Test
    fun stubEnginesStayUnavailable() = runTest {
        val stubs = listOf(MediaPipeEngine(), LiteRtLmEngine(), MlcEngine(), QnnEngine())
        stubs.forEach { engine ->
            assertFalse(engine.available)
            val events = mutableListOf<GenerateEvent>()
            engine.generate(GenerateRequest(emptyList())) { events += it }
            assertTrue(events.single() is GenerateEvent.Failed)
        }
    }
}
