package dev.sevin.ctrl.agent

import org.json.JSONArray
import org.json.JSONObject

/**
 * Parses model output into CTRL tool calls.
 * Accepts OpenAI-style tool_calls, a JSON object/array in content, or fenced JSON.
 */
object ToolCallParser {
    private val FENCE = Regex("```(?:json)?\\s*([\\s\\S]*?)```", RegexOption.IGNORE_CASE)

    fun parseChatCompletion(body: String): ParsedTurn {
        return try {
            val root = JSONObject(body)
            val choice = root.optJSONArray("choices")?.optJSONObject(0)
            val message = choice?.optJSONObject("message")
            if (message != null) {
                val content = message.optString("content", "")
                val toolCalls = message.optJSONArray("tool_calls")
                if (toolCalls != null && toolCalls.length() > 0) {
                    val calls = mutableListOf<ToolCall>()
                    for (i in 0 until toolCalls.length()) {
                        val item = toolCalls.optJSONObject(i) ?: continue
                        val fn = item.optJSONObject("function") ?: item
                        val name = fn.optString("name")
                        val args = parseArgs(fn.opt("arguments"))
                        parseNamed(name, args)?.let { calls += it }
                    }
                    return ParsedTurn(content, calls)
                }
                return parseContent(content)
            }
            // Local engines may return raw content.
            parseContent(body)
        } catch (e: Exception) {
            parseContent(body)
        }
    }

    fun parseContent(content: String): ParsedTurn {
        val trimmed = content.trim()
        if (trimmed.isEmpty()) return ParsedTurn("", emptyList())

        val fenced = FENCE.find(trimmed)?.groupValues?.getOrNull(1)?.trim()
        val candidate = fenced ?: extractJson(trimmed) ?: trimmed
        val calls = parseJsonCalls(candidate)
        if (calls.isNotEmpty()) {
            val text = if (fenced != null || candidate == trimmed) "" else trimmed.replace(candidate, "").trim()
            return ParsedTurn(text.ifBlank { trimmed }, calls)
        }
        return ParsedTurn(trimmed, emptyList())
    }

    fun parseNamed(name: String, args: JSONObject): ToolCall? {
        val n = name.trim().lowercase().replace('-', '_')
        return try {
            when (n) {
                "tap", "click", "long_press", "longpress" -> ToolCall.Tap(
                    index = optInt(args, "index", "i", "id"),
                    x = optInt(args, "x"),
                    y = optInt(args, "y"),
                    longPress = n.startsWith("long") || args.optBoolean("long", false) ||
                        args.optBoolean("long_press", false),
                )
                "type", "set_text", "input" -> ToolCall.TypeText(
                    text = args.optString("text", args.optString("value", "")),
                    index = optInt(args, "index", "i", "id"),
                )
                "swipe" -> ToolCall.Swipe(
                    x1 = args.optInt("x1"),
                    y1 = args.optInt("y1"),
                    x2 = args.optInt("x2"),
                    y2 = args.optInt("y2"),
                    durationMs = args.optInt("duration_ms", args.optInt("duration", 300)),
                )
                "scroll" -> ToolCall.Scroll(
                    index = optInt(args, "index", "i", "id"),
                    direction = args.optString("direction", args.optString("dir", "down")),
                )
                "global", "global_action" -> ToolCall.Global(
                    action = args.optString("action", args.optString("name", "")),
                )
                "open_app", "open" -> ToolCall.OpenApp(
                    target = args.optString("target", args.optString("package", args.optString("name", ""))),
                )
                "launch_app", "launch" -> ToolCall.LaunchApp(
                    target = args.optString("target", args.optString("package", args.optString("name", ""))),
                )
                "open_url", "browse", "goto" -> ToolCall.OpenUrl(
                    url = args.optString("url", args.optString("href", args.optString("target", ""))),
                )
                "download_url", "download" -> ToolCall.DownloadUrl(
                    url = args.optString("url", args.optString("href", "")),
                    filename = args.optString("filename", args.optString("file", args.optString("name", ""))),
                )
                "scroll_to", "scrollto" -> ToolCall.ScrollTo(
                    text = args.optString("text", args.optString("query", args.optString("target", ""))),
                )
                "wait_for", "waitfor" -> ToolCall.WaitFor(
                    text = args.optString("text", args.optString("query", "")),
                    timeoutMs = args.optInt("timeout", args.optInt("timeout_ms", args.optInt("ms", 8000))),
                )
                "wait", "sleep" -> ToolCall.Wait(ms = args.optInt("ms", args.optInt("duration_ms", 500)))
                "screenshot", "screen" -> ToolCall.Screenshot
                "ask_user", "ask" -> ToolCall.AskUser(
                    question = args.optString("question", args.optString("text", "Need your input")),
                )
                "done", "finish", "stop" -> ToolCall.Done(
                    summary = args.optString("summary", args.optString("text", "")),
                )
                "reply", "answer", "respond" -> ToolCall.Reply(
                    text = args.optString("text", args.optString("summary", args.optString("message", ""))),
                )
                "diagnostics", "diagnose", "debug" -> ToolCall.Diagnostics
                else -> null
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun parseJsonCalls(raw: String): List<ToolCall> {
        val text = raw.trim()
        if (text.isEmpty()) return emptyList()
        return try {
            when {
                text.startsWith("[") -> {
                    val arr = JSONArray(text)
                    (0 until arr.length()).mapNotNull { i ->
                        arr.optJSONObject(i)?.let { obj ->
                            parseNamed(obj.optString("tool", obj.optString("name")), argsOf(obj))
                        }
                    }
                }
                text.startsWith("{") -> {
                    val obj = JSONObject(text)
                    if (obj.has("tool_calls")) {
                        val arr = obj.getJSONArray("tool_calls")
                        (0 until arr.length()).mapNotNull { i ->
                            val item = arr.optJSONObject(i) ?: return@mapNotNull null
                            val fn = item.optJSONObject("function") ?: item
                            parseNamed(fn.optString("name"), parseArgs(fn.opt("arguments")))
                        }
                    } else {
                        listOfNotNull(
                            parseNamed(obj.optString("tool", obj.optString("name")), argsOf(obj)),
                        )
                    }
                }
                else -> emptyList()
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    private fun argsOf(obj: JSONObject): JSONObject {
        val nested = obj.opt("arguments") ?: obj.opt("args") ?: obj.opt("parameters")
        return when (nested) {
            is JSONObject -> nested
            is String -> parseArgs(nested)
            else -> obj
        }
    }

    private fun parseArgs(raw: Any?): JSONObject {
        return when (raw) {
            is JSONObject -> raw
            is String -> try {
                if (raw.isBlank()) JSONObject() else JSONObject(raw)
            } catch (_: Exception) {
                JSONObject()
            }
            else -> JSONObject()
        }
    }

    private fun extractJson(text: String): String? {
        val startObj = text.indexOf('{')
        val startArr = text.indexOf('[')
        val start = when {
            startObj < 0 -> startArr
            startArr < 0 -> startObj
            else -> minOf(startObj, startArr)
        }
        if (start < 0) return null
        val endObj = text.lastIndexOf('}')
        val endArr = text.lastIndexOf(']')
        val end = maxOf(endObj, endArr)
        if (end <= start) return null
        return text.substring(start, end + 1)
    }

    private fun optInt(obj: JSONObject, vararg keys: String): Int? {
        for (key in keys) {
            if (!obj.has(key) || obj.isNull(key)) continue
            val v = obj.opt(key)
            when (v) {
                is Number -> return v.toInt()
                is String -> v.toIntOrNull()?.let { return it }
            }
        }
        return null
    }
}
