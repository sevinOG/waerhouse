package dev.sevin.ctrl.overlay

data class OverlayRect(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
) {
    fun contains(x: Int, y: Int): Boolean =
        x in left until right && y in top until bottom
}

object OverlayHit {
    fun covers(rect: OverlayRect?, x: Int, y: Int): Boolean =
        rect != null && rect.contains(x, y)

    fun segmentHits(rect: OverlayRect?, x1: Int, y1: Int, x2: Int, y2: Int): Boolean {
        if (rect == null) return false
        if (rect.contains(x1, y1) || rect.contains(x2, y2)) return true
        val samples = 8
        for (i in 1 until samples) {
            val t = i / samples.toFloat()
            val x = (x1 + (x2 - x1) * t).toInt()
            val y = (y1 + (y2 - y1) * t).toInt()
            if (rect.contains(x, y)) return true
        }
        return false
    }
}
