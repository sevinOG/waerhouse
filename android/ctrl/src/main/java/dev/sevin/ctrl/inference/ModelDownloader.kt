package dev.sevin.ctrl.inference

import android.app.DownloadManager
import android.content.Context
import android.net.Uri
import android.os.Environment
import java.io.File

data class DownloadProgress(
    val modelId: String,
    val bytes: Long,
    val total: Long,
    val status: String,
    val done: Boolean,
    val error: String? = null,
)

/**
 * Hugging Face downloads through DownloadManager, with resume and a SHA-256 check.
 * Files land in app-private storage. Models are not bundled in the APK.
 */
class ModelDownloader(private val context: Context) {
    private val app = context.applicationContext
    private val prefs = app.getSharedPreferences("ctrl_model_downloads", Context.MODE_PRIVATE)
    private val store = ModelStore(app)
    private val finishLock = Any()

    fun enqueue(model: CatalogModel): Long {
        val existing = prefs.getLong(idKey(model.id), -1L)
        if (existing > 0 && stillActive(existing)) return existing
        val request = DownloadManager.Request(Uri.parse(model.url)).apply {
            setTitle(model.title)
            setDescription("Downloading local model")
            setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE)
            setAllowedOverMetered(true)
            setAllowedOverRoaming(true)
            setDestinationInExternalFilesDir(app, Environment.DIRECTORY_DOWNLOADS, model.fileName + ".part")
        }
        val id = manager().enqueue(request)
        prefs.edit().putLong(idKey(model.id), id).putString(modelKey(id), model.id).apply()
        return id
    }

    fun progress(model: CatalogModel): DownloadProgress {
        val dest = store.fileFor(model)
        if (dest.isFile && dest.length() > 0) {
            return DownloadProgress(model.id, dest.length(), dest.length(), "ready", true)
        }
        val id = prefs.getLong(idKey(model.id), -1L)
        if (id <= 0) return DownloadProgress(model.id, 0, model.sizeBytes, "idle", false)
        val query = DownloadManager.Query().setFilterById(id)
        manager().query(query)?.use { cursor ->
            if (!cursor.moveToFirst()) {
                return DownloadProgress(model.id, 0, model.sizeBytes, "missing", false, "Download record missing")
            }
            val status = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
            val bytes = cursor.getLong(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR))
            val total = cursor.getLong(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES))
                .takeIf { it > 0 } ?: model.sizeBytes
            return when (status) {
                DownloadManager.STATUS_SUCCESSFUL ->
                    DownloadProgress(model.id, bytes, total, "verifying", false)
                DownloadManager.STATUS_FAILED -> {
                    val reason = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_REASON))
                    DownloadProgress(model.id, bytes, total, "failed", false, "Download failed ($reason)")
                }
                DownloadManager.STATUS_PAUSED -> DownloadProgress(model.id, bytes, total, "paused", false)
                DownloadManager.STATUS_RUNNING -> DownloadProgress(model.id, bytes, total, "running", false)
                else -> DownloadProgress(model.id, bytes, total, "pending", false)
            }
        }
        return DownloadProgress(model.id, 0, model.sizeBytes, "unknown", false)
    }

    fun onDownloadComplete(downloadId: Long): DownloadProgress? {
        val modelId = prefs.getString(modelKey(downloadId), null) ?: return null
        val model = ModelCatalog.byId(modelId) ?: return null
        return completeIfReady(model)
    }

    /** Hash and move a finished download. Call off the main thread. */
    fun completeIfReady(model: CatalogModel): DownloadProgress {
        synchronized(finishLock) {
            val dest = store.fileFor(model)
            if (dest.isFile && dest.length() > 0) {
                return DownloadProgress(model.id, dest.length(), dest.length(), "ready", true)
            }
            val id = prefs.getLong(idKey(model.id), -1L)
            if (id <= 0) return progress(model)
            manager().query(DownloadManager.Query().setFilterById(id))?.use { cursor ->
                if (!cursor.moveToFirst()) {
                    return DownloadProgress(model.id, 0, model.sizeBytes, "missing", false, "Download record missing")
                }
                val status = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
                if (status == DownloadManager.STATUS_SUCCESSFUL) return finish(model, id)
            }
            return progress(model)
        }
    }

    private fun finish(model: CatalogModel, downloadId: Long): DownloadProgress {
        val part = partialFile(model)
        if (!part.isFile) {
            return DownloadProgress(model.id, 0, model.sizeBytes, "failed", false, "Downloaded file missing")
        }
        val hash = Sha256.of(part)
        if (!ModelCatalog.shaMatches(model.sha256, hash)) {
            part.delete()
            prefs.edit().remove(idKey(model.id)).apply()
            return DownloadProgress(model.id, 0, model.sizeBytes, "failed", false, "SHA-256 mismatch")
        }
        val dest = store.fileFor(model)
        dest.parentFile?.mkdirs()
        if (dest.exists()) dest.delete()
        if (!part.renameTo(dest)) {
            part.copyTo(dest, overwrite = true)
            part.delete()
        }
        prefs.edit().remove(idKey(model.id)).apply()
        manager().remove(downloadId)
        return DownloadProgress(model.id, dest.length(), dest.length(), "ready", true)
    }

    private fun partialFile(model: CatalogModel): File {
        val dir = app.getExternalFilesDir(Environment.DIRECTORY_DOWNLOADS) ?: app.filesDir
        return File(dir, model.fileName + ".part")
    }

    private fun stillActive(id: Long): Boolean {
        manager().query(DownloadManager.Query().setFilterById(id))?.use { cursor ->
            if (!cursor.moveToFirst()) return false
            val status = cursor.getInt(cursor.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))
            return status == DownloadManager.STATUS_RUNNING ||
                status == DownloadManager.STATUS_PENDING ||
                status == DownloadManager.STATUS_PAUSED
        }
        return false
    }

    private fun manager(): DownloadManager =
        app.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager

    private fun idKey(modelId: String) = "dl_$modelId"
    private fun modelKey(downloadId: Long) = "model_$downloadId"
}
