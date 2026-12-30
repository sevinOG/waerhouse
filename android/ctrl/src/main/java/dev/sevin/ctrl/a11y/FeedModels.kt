package dev.sevin.ctrl.a11y

data class Bounds(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
) {
    val centerX: Int get() = (left + right) / 2
    val centerY: Int get() = (top + bottom) / 2
    val width: Int get() = (right - left).coerceAtLeast(0)
    val height: Int get() = (bottom - top).coerceAtLeast(0)
}

data class RawNode(
    val className: String = "",
    val text: String? = null,
    val contentDescription: String? = null,
    val viewId: String? = null,
    val hint: String? = null,
    val packageName: String = "",
    val bounds: Bounds = Bounds(0, 0, 0, 0),
    val clickable: Boolean = false,
    val longClickable: Boolean = false,
    val editable: Boolean = false,
    val scrollable: Boolean = false,
    val checked: Boolean? = null,
    val focused: Boolean = false,
    val password: Boolean = false,
    val enabled: Boolean = true,
    val children: List<RawNode> = emptyList(),
)

data class IndexedNode(
    val index: Int,
    val className: String,
    val text: String?,
    val contentDescription: String?,
    val viewId: String?,
    val hint: String? = null,
    val bounds: Bounds,
    val clickable: Boolean,
    val editable: Boolean,
    val scrollable: Boolean,
    val checked: Boolean?,
    val focused: Boolean,
    val password: Boolean,
)

data class FeedSnapshot(
    val packageName: String,
    val json: String,
    val nodes: List<IndexedNode>,
    val meaningfulCount: Int,
    val truncated: Boolean,
    val locked: Boolean = false,
    val windowList: String = "",
) {
    fun node(index: Int): IndexedNode? = nodes.firstOrNull { it.index == index }

    fun isSparse(threshold: Int): Boolean = meaningfulCount < threshold
}
