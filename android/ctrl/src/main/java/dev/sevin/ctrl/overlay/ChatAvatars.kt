package dev.sevin.ctrl.overlay

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Shader
import android.widget.ImageView
import dev.sevin.ctrl.HostBridge
import dev.sevin.ctrl.R
import java.net.HttpURLConnection
import java.net.URL
import java.util.concurrent.ConcurrentHashMap

/** Loads the same agent PNG Waerhouse chat shows, round-cropped. Falls back to the logo drawable. */
object ChatAvatars {
    private val cache = ConcurrentHashMap<String, Bitmap>()
    private val missing = ConcurrentHashMap.newKeySet<String>()

    fun show(view: ImageView, agentId: String, avatarUrl: String?) {
        view.clipToOutline = true
        view.outlineProvider = CircleOutline
        val cached = cache[agentId]
        if (cached != null) {
            view.setPadding(0, 0, 0, 0)
            view.setImageBitmap(cached)
            return
        }
        view.setImageResource(R.drawable.chat_head_logo)
        if (agentId.isBlank() || avatarUrl.isNullOrBlank() || missing.contains(agentId)) return
        Thread {
            val bitmap = fetch(avatarUrl)
            view.post {
                if (bitmap == null) {
                    missing.add(agentId)
                    view.setImageResource(R.drawable.chat_head_logo)
                } else {
                    val round = roundCrop(bitmap, 128)
                    cache[agentId] = round
                    view.setPadding(0, 0, 0, 0)
                    view.setImageBitmap(round)
                }
            }
        }.start()
    }

    fun preview(agentId: String, bitmap: Bitmap?) {
        if (bitmap == null) missing.add(agentId) else cache[agentId] = roundCrop(bitmap, 128)
    }

    private fun fetch(path: String): Bitmap? {
        val origin = HostBridge.origin()
        val token = HostBridge.token()
        if (origin.isBlank() || token.isBlank()) return null
        val url = if (path.startsWith("http")) path else origin + path
        return try {
            val conn = (URL(url).openConnection() as HttpURLConnection).apply {
                connectTimeout = 4000
                readTimeout = 4000
                setRequestProperty("Authorization", "Bearer $token")
            }
            conn.inputStream.use { BitmapFactory.decodeStream(it) }
        } catch (_: Exception) {
            null
        }
    }

    fun roundCrop(src: Bitmap, size: Int): Bitmap {
        val scaled = Bitmap.createScaledBitmap(src, size, size, true)
        val out = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = BitmapShader(scaled, Shader.TileMode.CLAMP, Shader.TileMode.CLAMP)
        }
        Canvas(out).drawCircle(size / 2f, size / 2f, size / 2f, paint)
        return out
    }

    private object CircleOutline : android.view.ViewOutlineProvider() {
        override fun getOutline(view: android.view.View, outline: android.graphics.Outline) {
            outline.setOval(0, 0, view.width, view.height)
        }
    }
}
