package dev.sevin.ctrl.capture

import android.graphics.Bitmap
import android.util.Base64
import java.io.ByteArrayOutputStream

object ScreenshotEncoder {
    fun encode(source: Bitmap, maxWidth: Int = 720, quality: Int = 55): ScreenshotResult {
        val scaled = scale(source, maxWidth)
        return try {
            val black = ScreenCaptureManager.isMostlyBlack(scaled)
            val out = ByteArrayOutputStream()
            scaled.compress(Bitmap.CompressFormat.JPEG, quality, out)
            val bytes = out.toByteArray()
            ScreenshotResult(
                jpeg = bytes,
                base64 = Base64.encodeToString(bytes, Base64.NO_WRAP),
                secureBlack = black,
                error = if (black) "Frame is black; the foreground app may use FLAG_SECURE" else null,
            )
        } finally {
            if (scaled !== source) scaled.recycle()
        }
    }

    private fun scale(source: Bitmap, maxWidth: Int): Bitmap {
        val width = source.width.coerceAtLeast(1)
        if (width <= maxWidth) {
            return if (source.config == Bitmap.Config.ARGB_8888) source
            else source.copy(Bitmap.Config.ARGB_8888, false) ?: source
        }
        val height = (source.height * (maxWidth.toFloat() / width)).toInt().coerceAtLeast(1)
        val software = if (source.config == Bitmap.Config.HARDWARE) {
            source.copy(Bitmap.Config.ARGB_8888, false) ?: source
        } else {
            source
        }
        return Bitmap.createScaledBitmap(software, maxWidth, height, true)
    }
}
