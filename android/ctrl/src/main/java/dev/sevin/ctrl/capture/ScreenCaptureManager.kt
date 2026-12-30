package dev.sevin.ctrl.capture

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.PixelFormat
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.Image
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Handler
import android.os.HandlerThread
import android.util.Base64
import android.util.DisplayMetrics
import android.view.WindowManager
import java.io.ByteArrayOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class ScreenshotResult(
    val jpeg: ByteArray?,
    val base64: String?,
    val secureBlack: Boolean,
    val error: String? = null,
)

class ScreenCaptureManager(private val context: Context) {
    private val lock = Any()
    private var projection: MediaProjection? = null
    private var display: VirtualDisplay? = null
    private var reader: ImageReader? = null
    private var captureWidth = 0
    private var captureHeight = 0
    private var densityDpi = 0
    private var imageThread: HandlerThread? = null
    private var imageHandler: Handler? = null
    private val frameSignal = AtomicBoolean(false)
    @Volatile
    private var frameLatch: CountDownLatch? = null

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            synchronized(lock) {
                releasePipelineLocked()
                projection = null
            }
        }
    }

    val ready: Boolean
        get() = synchronized(lock) { projection != null }

    fun start(resultCode: Int, data: Intent) {
        synchronized(lock) {
            if (projection != null) return
            val mgr = context.getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            projection = try {
                mgr.getMediaProjection(resultCode, data)
            } catch (_: Exception) {
                null
            }
            projection?.registerCallback(projectionCallback, mainHandler())
        }
    }

    fun stop() {
        synchronized(lock) {
            releasePipelineLocked()
            val proj = projection
            projection = null
            try {
                proj?.unregisterCallback(projectionCallback)
            } catch (_: Exception) {
            }
            try {
                proj?.stop()
            } catch (_: Exception) {
            }
        }
    }

    fun capture(maxWidth: Int = 720, quality: Int = 55): ScreenshotResult {
        synchronized(lock) {
            val proj = projection
                ?: return ScreenshotResult(null, null, false, RECONSENT)
            return try {
                ensurePipelineLocked(proj)
                val image = awaitFreshFrameLocked()
                    ?: return ScreenshotResult(null, null, false, "No frame")
                image.use { img ->
                    val scaled = imageToScaledBitmap(img, maxWidth)
                    try {
                        val black = isMostlyBlack(scaled)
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
                        scaled.recycle()
                    }
                }
            } catch (_: SecurityException) {
                markDeadLocked()
                ScreenshotResult(null, null, false, RECONSENT)
            } catch (e: Exception) {
                if (projection == null) {
                    ScreenshotResult(null, null, false, RECONSENT)
                } else {
                    ScreenshotResult(null, null, false, e.message ?: "screenshot failed")
                }
            }
        }
    }

    private fun ensurePipelineLocked(proj: MediaProjection) {
        val metrics = currentMetrics()
        val srcW = metrics.widthPixels.coerceAtLeast(1)
        val srcH = metrics.heightPixels.coerceAtLeast(1)
        val dpi = metrics.densityDpi
        if (display != null && reader != null && captureWidth == srcW && captureHeight == srcH) {
            return
        }
        if (display != null && reader != null) {
            resizeLocked(srcW, srcH, dpi)
            return
        }
        startPipelineLocked(proj, srcW, srcH, dpi)
    }

    private fun startPipelineLocked(proj: MediaProjection, srcW: Int, srcH: Int, dpi: Int) {
        ensureImageThreadLocked()
        val imageReader = ImageReader.newInstance(srcW, srcH, PixelFormat.RGBA_8888, 3)
        imageReader.setOnImageAvailableListener({
            frameSignal.set(true)
            frameLatch?.countDown()
        }, imageHandler)
        reader = imageReader
        display = proj.createVirtualDisplay(
            "ctrl-cap",
            srcW,
            srcH,
            dpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader.surface,
            null,
            imageHandler,
        )
        captureWidth = srcW
        captureHeight = srcH
        densityDpi = dpi
    }

    private fun resizeLocked(srcW: Int, srcH: Int, dpi: Int) {
        val oldReader = reader
        val imageReader = ImageReader.newInstance(srcW, srcH, PixelFormat.RGBA_8888, 3)
        imageReader.setOnImageAvailableListener({
            frameSignal.set(true)
            frameLatch?.countDown()
        }, imageHandler)
        display?.resize(srcW, srcH, dpi)
        display?.surface = imageReader.surface
        reader = imageReader
        oldReader?.close()
        captureWidth = srcW
        captureHeight = srcH
        densityDpi = dpi
    }

    private fun awaitFreshFrameLocked(): Image? {
        val imageReader = reader ?: return null
        frameSignal.set(false)
        val latch = CountDownLatch(1)
        frameLatch = latch
        // Drain a stale frame so the next available image is current.
        imageReader.acquireLatestImage()?.close()
        latch.await(450, TimeUnit.MILLISECONDS)
        frameLatch = null
        repeat(4) {
            val image = imageReader.acquireLatestImage()
            if (image != null) return image
            Thread.sleep(40)
        }
        return imageReader.acquireLatestImage()
    }

    private fun markDeadLocked() {
        releasePipelineLocked()
        projection = null
    }

    private fun releasePipelineLocked() {
        try {
            display?.release()
        } catch (_: Exception) {
        }
        try {
            reader?.close()
        } catch (_: Exception) {
        }
        display = null
        reader = null
        captureWidth = 0
        captureHeight = 0
        imageThread?.quitSafely()
        imageThread = null
        imageHandler = null
    }

    private fun ensureImageThreadLocked() {
        if (imageThread != null) return
        val thread = HandlerThread("ctrl-capture")
        thread.start()
        imageThread = thread
        imageHandler = Handler(thread.looper)
    }

    private fun currentMetrics(): DisplayMetrics {
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val metrics = DisplayMetrics()
        @Suppress("DEPRECATION")
        wm.defaultDisplay.getRealMetrics(metrics)
        return metrics
    }

    private fun mainHandler(): Handler = Handler(context.mainLooper)

    companion object {
        const val RECONSENT = "screenshot unavailable, need re-consent"

        fun imageToScaledBitmap(image: Image, maxWidth: Int): Bitmap {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride.coerceAtLeast(1)
            val rowStride = plane.rowStride
            val srcW = image.width.coerceAtLeast(1)
            val srcH = image.height.coerceAtLeast(1)
            val sample = ((srcW + maxWidth - 1) / maxWidth).coerceAtLeast(1)
            val dstW = (srcW / sample).coerceAtLeast(1)
            val dstH = (srcH / sample).coerceAtLeast(1)
            val bitmap = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
            val row = IntArray(dstW)
            buffer.rewind()
            for (y in 0 until dstH) {
                val srcY = (y * sample).coerceAtMost(srcH - 1)
                for (x in 0 until dstW) {
                    val srcX = (x * sample).coerceAtMost(srcW - 1)
                    val offset = srcY * rowStride + srcX * pixelStride
                    val r = buffer.get(offset).toInt() and 0xff
                    val g = buffer.get(offset + 1).toInt() and 0xff
                    val b = buffer.get(offset + 2).toInt() and 0xff
                    val a = if (pixelStride >= 4) buffer.get(offset + 3).toInt() and 0xff else 0xff
                    row[x] = (a shl 24) or (r shl 16) or (g shl 8) or b
                }
                bitmap.setPixels(row, 0, dstW, 0, y, dstW, 1)
            }
            return bitmap
        }

        fun isMostlyBlack(bitmap: Bitmap, threshold: Int = 8, ratio: Float = 0.98f): Boolean {
            val w = bitmap.width
            val h = bitmap.height
            if (w == 0 || h == 0) return true
            var dark = 0
            var total = 0
            val stepX = (w / 24).coerceAtLeast(1)
            val stepY = (h / 24).coerceAtLeast(1)
            var y = 0
            while (y < h) {
                var x = 0
                while (x < w) {
                    val c = bitmap.getPixel(x, y)
                    val r = (c shr 16) and 0xff
                    val g = (c shr 8) and 0xff
                    val b = c and 0xff
                    if (r <= threshold && g <= threshold && b <= threshold) dark++
                    total++
                    x += stepX
                }
                y += stepY
            }
            return total > 0 && dark.toFloat() / total >= ratio
        }
    }
}
