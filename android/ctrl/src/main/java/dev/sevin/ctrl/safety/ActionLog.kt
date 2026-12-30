package dev.sevin.ctrl.safety

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class ActionLog(context: Context) {
    private val file = File(context.filesDir, "action-log.txt")
    private val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)

    @Synchronized
    fun append(line: String) {
        val safe = ChatHistoryStore.sanitize(line)
        file.appendText("${fmt.format(Date())}  $safe\n")
    }

    @Synchronized
    fun read(): String = if (file.exists()) file.readText() else "(empty)"

    @Synchronized
    fun lastLines(count: Int): String {
        if (!file.exists()) return "(empty)"
        val lines = file.readLines()
        if (lines.isEmpty()) return "(empty)"
        return lines.takeLast(count.coerceAtLeast(1)).joinToString("\n")
    }

    @Synchronized
    fun clear() {
        if (file.exists()) file.writeText("")
    }
}
