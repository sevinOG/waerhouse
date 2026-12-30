package dev.sevin.ctrl.inference

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import java.io.File
import java.io.InputStream

/** Copies a picked GGUF into app storage. llama.cpp never sees a content URI or a /proc fd path. */
object GgufFiles {
    const val NOT_GGUF = "That file is not a GGUF model"

    fun looksLikeGguf(header: ByteArray): Boolean {
        return header.size >= 4 &&
            header[0] == 'G'.code.toByte() &&
            header[1] == 'G'.code.toByte() &&
            header[2] == 'U'.code.toByte() &&
            header[3] == 'F'.code.toByte()
    }

    fun looksLikeGguf(file: File): Boolean {
        if (!file.isFile || file.length() < 4) return false
        val header = ByteArray(4)
        file.inputStream().use { input ->
            if (input.read(header) != 4) return false
        }
        return looksLikeGguf(header)
    }

    fun sanitizeDisplayName(raw: String?): String {
        val base = raw.orEmpty().substringAfterLast('/').substringAfterLast('\\').trim()
        val cleaned = buildString {
            for (ch in base) {
                append(if (ch.isLetterOrDigit() || ch == '.' || ch == '-' || ch == '_') ch else '_')
            }
        }.trim('_').ifBlank { "imported.gguf" }
        return if (cleaned.endsWith(".gguf", ignoreCase = true)) cleaned else "$cleaned.gguf"
    }

    fun importDir(context: Context): File {
        val root = context.applicationContext.getExternalFilesDir(null)
            ?: context.applicationContext.filesDir
        return File(root, "models").apply { mkdirs() }
    }

    fun displayName(context: Context, uri: Uri): String {
        val resolver = context.contentResolver
        resolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            val index = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (index >= 0 && cursor.moveToFirst()) {
                val name = cursor.getString(index)
                if (!name.isNullOrBlank()) return name
            }
        }
        return uri.lastPathSegment ?: "imported.gguf"
    }

    fun importUri(context: Context, uri: Uri): File {
        val name = sanitizeDisplayName(displayName(context, uri))
        val dest = File(importDir(context), name)
        val size = context.contentResolver.openAssetFileDescriptor(uri, "r")?.use { it.length } ?: -1L
        if (dest.isFile && size > 0 && dest.length() == size && looksLikeGguf(dest)) {
            return dest
        }
        val input = context.contentResolver.openInputStream(uri)
            ?: throw IllegalStateException("Cannot open that file")
        return input.use { copyStream(it, dest) }
    }

    fun copyStream(input: InputStream, dest: File): File {
        dest.parentFile?.mkdirs()
        val part = File(dest.parentFile, dest.name + ".part")
        try {
            part.outputStream().use { output -> input.copyTo(output) }
            if (!looksLikeGguf(part)) {
                part.delete()
                throw IllegalStateException(NOT_GGUF)
            }
            if (dest.exists()) dest.delete()
            if (!part.renameTo(dest)) {
                part.copyTo(dest, overwrite = true)
                part.delete()
            }
            return dest
        } catch (error: Exception) {
            part.delete()
            throw error
        }
    }

    fun requireGguf(path: String) {
        if (path.startsWith("/proc/")) {
            throw IllegalStateException("GGUF path must be a real file, not $path")
        }
        val file = File(path)
        if (!looksLikeGguf(file)) throw IllegalStateException(NOT_GGUF)
    }
}
