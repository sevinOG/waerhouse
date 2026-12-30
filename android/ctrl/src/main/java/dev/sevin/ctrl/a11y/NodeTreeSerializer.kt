package dev.sevin.ctrl.a11y

/**
 * Serializes an accessibility tree into compact JSON with short indices.
 * Pure Kotlin so it can be unit-tested without the Android framework.
 * Walks iteratively so deep trees such as Discord cannot overflow the stack.
 */
object NodeTreeSerializer {
    const val DEFAULT_MAX_NODES = 120
    const val DEFAULT_MAX_CHARS = 12_000
    const val DEFAULT_MAX_DEPTH = 40
    const val MAX_FIELD = 80

    fun serialize(
        root: RawNode?,
        packageName: String,
        maxNodes: Int = DEFAULT_MAX_NODES,
        maxChars: Int = DEFAULT_MAX_CHARS,
        maxDepth: Int = DEFAULT_MAX_DEPTH,
        locked: Boolean = false,
        windowList: String = "",
    ): FeedSnapshot {
        val pkg = packageName.ifBlank { WindowSelector.UNKNOWN_PACKAGE }
        if (root == null) {
            val empty = """{"pkg":${quote(pkg)},"locked":${LockState.feedFlag(locked)},"n":0,"nodes":[]}"""
            return FeedSnapshot(pkg, empty, emptyList(), 0, false, locked, windowList)
        }

        val kept = mutableListOf<IndexedNode>()
        var truncated = collect(root, kept, maxNodes, maxDepth)
        val meaningful = kept.count { isMeaningful(it) }

        val sb = StringBuilder()
        sb.append("{\"pkg\":").append(quote(pkg))
        sb.append(",\"locked\":").append(LockState.feedFlag(locked))
        sb.append(",\"n\":").append(kept.size)
        sb.append(",\"nodes\":[")
        if (kept.size >= maxNodes) truncated = true
        for ((i, node) in kept.withIndex()) {
            if (i > 0) sb.append(',')
            val piece = encode(node)
            if (sb.length + piece.length + 2 > maxChars) {
                truncated = true
                break
            }
            sb.append(piece)
        }
        sb.append("]}")
        val json = if (sb.length > maxChars) sb.substring(0, maxChars) else sb.toString()
        return FeedSnapshot(pkg, json, kept, meaningful, truncated, locked, windowList)
    }

    fun isMeaningful(node: RawNode): Boolean {
        if (!node.text.isNullOrBlank()) return true
        if (!node.contentDescription.isNullOrBlank()) return true
        if (!node.hint.isNullOrBlank()) return true
        if (node.clickable || node.editable || node.scrollable || node.focused) return true
        if (node.checked != null) return true
        if (node.password) return true
        return false
    }

    private fun isMeaningful(node: IndexedNode): Boolean {
        if (!node.text.isNullOrBlank()) return true
        if (!node.contentDescription.isNullOrBlank()) return true
        if (!node.hint.isNullOrBlank()) return true
        if (node.clickable || node.editable || node.scrollable || node.focused) return true
        if (node.checked != null) return true
        if (node.password) return true
        return false
    }

    private fun collect(
        root: RawNode,
        out: MutableList<IndexedNode>,
        maxNodes: Int,
        maxDepth: Int,
    ): Boolean {
        var truncated = false
        val stack = ArrayDeque<Pair<RawNode, Int>>()
        stack.addLast(root to 0)
        while (stack.isNotEmpty()) {
            if (out.size >= maxNodes) {
                truncated = true
                break
            }
            val (node, depth) = stack.removeLast()
            if (shouldKeep(node)) {
                out += IndexedNode(
                    index = out.size,
                    className = shortClass(node.className),
                    text = clip(node.text),
                    contentDescription = clip(node.contentDescription),
                    viewId = clip(node.viewId, 60),
                    hint = clip(node.hint),
                    bounds = node.bounds,
                    clickable = node.clickable,
                    editable = node.editable,
                    scrollable = node.scrollable,
                    checked = node.checked,
                    focused = node.focused,
                    password = node.password,
                )
            }
            if (depth >= maxDepth) {
                if (node.children.isNotEmpty()) truncated = true
                continue
            }
            for (i in node.children.indices.reversed()) {
                stack.addLast(node.children[i] to (depth + 1))
            }
        }
        return truncated
    }

    private fun shouldKeep(node: RawNode): Boolean {
        if (isMeaningful(node)) return true
        return node.children.isEmpty() && node.bounds.width > 0 && node.bounds.height > 0 &&
            (node.longClickable || node.enabled.not())
    }

    private fun encode(node: IndexedNode): String {
        val sb = StringBuilder()
        sb.append("{\"i\":").append(node.index)
        sb.append(",\"c\":").append(quote(node.className))
        node.text?.let { sb.append(",\"t\":").append(quote(it)) }
        node.contentDescription?.let { sb.append(",\"d\":").append(quote(it)) }
        node.viewId?.let { sb.append(",\"v\":").append(quote(it)) }
        node.hint?.let { sb.append(",\"h\":").append(quote(it)) }
        sb.append(",\"b\":[").append(node.bounds.left).append(',')
            .append(node.bounds.top).append(',')
            .append(node.bounds.right).append(',')
            .append(node.bounds.bottom).append(']')
        if (node.clickable) sb.append(",\"clk\":1")
        if (node.editable) sb.append(",\"ed\":1")
        if (node.scrollable) sb.append(",\"scr\":1")
        node.checked?.let { sb.append(",\"chk\":").append(if (it) 1 else 0) }
        if (node.focused) sb.append(",\"f\":1")
        if (node.password) sb.append(",\"pw\":1")
        sb.append('}')
        return sb.toString()
    }

    private fun shortClass(name: String): String {
        val trimmed = name.substringAfterLast('.')
        return clip(trimmed, 32) ?: ""
    }

    private fun clip(value: String?, max: Int = MAX_FIELD): String? {
        if (value.isNullOrBlank()) return null
        val compact = value.replace('\n', ' ').trim()
        if (compact.isEmpty()) return null
        return if (compact.length <= max) compact else compact.take(max - 1) + "…"
    }

    internal fun quote(value: String): String {
        val sb = StringBuilder("\"")
        for (ch in value) {
            when (ch) {
                '\\' -> sb.append("\\\\")
                '"' -> sb.append("\\\"")
                '\n' -> sb.append("\\n")
                '\r' -> sb.append("\\r")
                '\t' -> sb.append("\\t")
                else -> if (ch.code < 0x20) sb.append("\\u%04x".format(ch.code)) else sb.append(ch)
            }
        }
        sb.append('"')
        return sb.toString()
    }
}
