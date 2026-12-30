package dev.sevin.ctrl.download

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import android.os.Environment
import okhttp3.OkHttpClient
import okhttp3.Request
import java.util.concurrent.TimeUnit

data class DownloadProgress(
    val ok: Boolean,
    val message: String,
    val bytes: Long = -1,
    val total: Long = -1,
)

class FileDownloader(private val context: Context) {
    private val http = OkHttpClient.Builder()
        .connectTimeout(20, TimeUnit.SECONDS)
        .readTimeout(30, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

    fun fetchText(url: String): String {
        val req = Request.Builder().url(url).get().build()
        http.newCall(req).execute().use { resp ->
            val body = resp.body?.string().orEmpty()
            if (!resp.isSuccessful) throw IllegalStateException("HTTP ${resp.code} for $url")
            return body
        }
    }

    fun contentLength(url: String): Long {
        return try {
            val req = Request.Builder().url(url).head().build()
            http.newCall(req).execute().use { resp ->
                resp.header("Content-Length")?.toLongOrNull() ?: -1L
            }
        } catch (_: Exception) {
            -1L
        }
    }

    fun download(url: String, filename: String, onProgress: (DownloadProgress) -> Unit): DownloadProgress {
        val safeName = filename.ifBlank { url.substringAfterLast('/').ifBlank { "download.bin" } }
            .substringAfterLast('/')
        val manager = context.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
        val request = DownloadManager.Request(Uri.parse(url))
            .setTitle(safeName)
            .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED)
            .setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, safeName)
            .setAllowedOverMetered(true)
            .setAllowedOverRoaming(true)
        val id = try {
            manager.enqueue(request)
        } catch (e: Exception) {
            return DownloadProgress(false, "download failed: ${e.message}")
        }
        val started = System.currentTimeMillis()
        while (System.currentTimeMillis() - started < 30 * 60 * 1000L) {
            val query = DownloadManager.Query().setFilterById(id)
            manager.query(query)?.use { cursor ->
                if (!cursor.moveToFirst()) {
                    return DownloadProgress(false, "download disappeared")
                }
                val status = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
                val soFar = cursor.getLong(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR))
                val total = cursor.getLong(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES))
                when (status) {
                    DownloadManager.STATUS_SUCCESSFUL -> {
                        val done = DownloadProgress(true, "downloaded $safeName to Downloads ($soFar bytes)", soFar, total)
                        onProgress(done)
                        return done
                    }
                    DownloadManager.STATUS_FAILED -> {
                        val reason = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON))
                        return DownloadProgress(false, "download failed: reason $reason", soFar, total)
                    }
                    else -> {
                        val pct = if (total > 0) ((soFar * 100) / total).toInt() else 0
                        onProgress(DownloadProgress(true, "downloading $safeName $pct% ($soFar/$total)", soFar, total))
                    }
                }
            }
            Thread.sleep(500)
        }
        return DownloadProgress(false, "download timed out")
    }

    companion object {
        const val CONFIRM_BYTES = 2L * 1024L * 1024L * 1024L
    }
}
