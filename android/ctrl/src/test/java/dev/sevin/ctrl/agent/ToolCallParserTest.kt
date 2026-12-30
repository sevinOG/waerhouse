package dev.sevin.ctrl.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ToolCallParserTest {
    @Test
    fun parsesOpenAiToolCalls() {
        val body = """
            {"choices":[{"message":{"content":null,"tool_calls":[
              {"id":"1","type":"function","function":{"name":"tap","arguments":"{\"index\":12}"}},
              {"id":"2","type":"function","function":{"name":"done","arguments":"{\"summary\":\"opened inbox\"}"}}
            ]}}]}
        """.trimIndent()
        val turn = ToolCallParser.parseChatCompletion(body)
        assertEquals(2, turn.calls.size)
        val tap = turn.calls[0] as ToolCall.Tap
        assertEquals(12, tap.index)
        val done = turn.calls[1] as ToolCall.Done
        assertEquals("opened inbox", done.summary)
    }

    @Test
    fun parsesFencedJsonAndCoordinateTap() {
        val content = """
            I will tap the button.
            ```json
            {"tool":"tap","arguments":{"x":100,"y":200,"long":true}}
            ```
        """.trimIndent()
        val turn = ToolCallParser.parseContent(content)
        val tap = turn.calls.single() as ToolCall.Tap
        assertEquals(100, tap.x)
        assertEquals(200, tap.y)
        assertTrue(tap.longPress)
    }

    @Test
    fun parsesAllNamedTools() {
        assertTrue(ToolCallParser.parseContent("""{"tool":"type","text":"hello","index":3}""").calls.single() is ToolCall.TypeText)
        assertTrue(ToolCallParser.parseContent("""{"name":"swipe","x1":1,"y1":2,"x2":3,"y2":4}""").calls.single() is ToolCall.Swipe)
        assertTrue(ToolCallParser.parseContent("""{"tool":"scroll","direction":"up","index":4}""").calls.single() is ToolCall.Scroll)
        assertTrue(ToolCallParser.parseContent("""{"tool":"global","action":"home"}""").calls.single() is ToolCall.Global)
        assertTrue(ToolCallParser.parseContent("""{"tool":"open_app","target":"Settings"}""").calls.single() is ToolCall.OpenApp)
        assertTrue(ToolCallParser.parseContent("""{"tool":"wait","ms":250}""").calls.single() is ToolCall.Wait)
        assertTrue(ToolCallParser.parseContent("""{"tool":"screenshot"}""").calls.single() is ToolCall.Screenshot)
        assertTrue(ToolCallParser.parseContent("""{"tool":"ask_user","question":"Continue?"}""").calls.single() is ToolCall.AskUser)
        assertTrue(ToolCallParser.parseContent("""{"tool":"done"}""").calls.single() is ToolCall.Done)
        val reply = ToolCallParser.parseContent("""{"tool":"reply","text":"Feed is empty because CTRL was foreground."}""").calls.single() as ToolCall.Reply
        assertEquals("Feed is empty because CTRL was foreground.", reply.text)
        assertTrue(ToolCallParser.parseContent("""{"tool":"diagnostics"}""").calls.single() is ToolCall.Diagnostics)
        assertTrue(ToolCallParser.parseContent("""{"tool":"open_url","url":"https://huggingface.co"}""").calls.single() is ToolCall.OpenUrl)
        assertTrue(ToolCallParser.parseContent("""{"tool":"download_url","url":"https://x/a.gguf","filename":"a.gguf"}""").calls.single() is ToolCall.DownloadUrl)
        assertTrue(ToolCallParser.parseContent("""{"tool":"launch_app","target":"Chrome"}""").calls.single() is ToolCall.LaunchApp)
        assertTrue(ToolCallParser.parseContent("""{"tool":"scroll_to","text":"Files"}""").calls.single() is ToolCall.ScrollTo)
        assertTrue(ToolCallParser.parseContent("""{"tool":"wait_for","text":"Download"}""").calls.single() is ToolCall.WaitFor)
    }

    @Test
    fun plainTextIsNotAToolCall() {
        val turn = ToolCallParser.parseContent("The inbox is already open.")
        assertTrue(turn.calls.isEmpty())
        assertEquals("The inbox is already open.", turn.assistantText)
    }
}
