package dev.sevin.ctrl.overlay

import kotlin.math.hypot

/**
 * Pure chat-head placement math so snap, magnet, and dismiss can be unit-tested.
 */
object OverlayGestures {
    fun nearestSideX(bubbleX: Int, bubbleSize: Int, screenWidth: Int, margin: Int): Int {
        val center = bubbleX + bubbleSize / 2
        return if (center < screenWidth / 2) margin else (screenWidth - bubbleSize - margin).coerceAtLeast(margin)
    }

    fun clampY(y: Int, bubbleSize: Int, screenHeight: Int, margin: Int): Int {
        val maxY = (screenHeight - bubbleSize - margin).coerceAtLeast(margin)
        return y.coerceIn(margin, maxY)
    }

    fun distance(ax: Float, ay: Float, bx: Float, by: Float): Float = hypot(ax - bx, ay - by)

    fun inRadius(px: Float, py: Float, cx: Float, cy: Float, radius: Float): Boolean =
        distance(px, py, cx, cy) <= radius

    fun magnetize(
        bubbleCenterX: Float,
        bubbleCenterY: Float,
        targetX: Float,
        targetY: Float,
        magnetRadius: Float,
    ): Pair<Float, Float> {
        val dist = distance(bubbleCenterX, bubbleCenterY, targetX, targetY)
        if (dist >= magnetRadius || dist == 0f) return bubbleCenterX to bubbleCenterY
        val pull = 1f - (dist / magnetRadius)
        val nx = bubbleCenterX + (targetX - bubbleCenterX) * pull
        val ny = bubbleCenterY + (targetY - bubbleCenterY) * pull
        return nx to ny
    }

    fun flungOffEdge(
        bubbleX: Int,
        bubbleSize: Int,
        screenWidth: Int,
        velocityX: Float,
        minVelocity: Float = 1800f,
    ): Boolean {
        if (velocityX <= -minVelocity && bubbleX < screenWidth * 0.35f) return true
        if (velocityX >= minVelocity && bubbleX + bubbleSize > screenWidth * 0.65f) return true
        if (bubbleX + bubbleSize / 2 < 0) return true
        if (bubbleX + bubbleSize / 2 > screenWidth) return true
        return false
    }
}
