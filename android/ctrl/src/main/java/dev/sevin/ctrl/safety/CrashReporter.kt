package dev.sevin.ctrl.safety

import android.content.Context
import android.os.Build
import java.io.File
import java.io.PrintWriter
import java.io.StringWriter

object CrashReporter {
    fun install(context: Context) {
        val app = context.applicationContext
        val previous = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, error ->
            try {
                writeCrash(app, error, thread.name)
            } catch (_: Exception) {
            }
            try {
                if (dev.sevin.ctrl.CtrlApp.instance.runtime.agent.running) {
                    dev.sevin.ctrl.CtrlApp.instance.runtime.endRunPower("crash")
                } else {
                    dev.sevin.ctrl.CtrlApp.instance.runtime.wakeLock.release("crash")
                }
            } catch (_: Exception) {
            }
            previous?.uncaughtException(thread, error)
        }
    }

    fun crashFile(context: Context): File {
        val dir = File(context.filesDir, "crash")
        if (!dir.exists()) dir.mkdirs()
        return File(dir, "last_crash.txt")
    }

    fun readLastCrash(context: Context): String? {
        val file = crashFile(context)
        return if (file.exists() && file.length() > 0L) file.readText() else null
    }

    fun clearLastCrash(context: Context) {
        val file = crashFile(context)
        if (file.exists()) file.delete()
    }

    fun note(context: Context, message: String, error: Throwable? = null) {
        try {
            val file = crashFile(context)
            val extra = buildString {
                appendLine()
                appendLine("NOTE ${System.currentTimeMillis()}: $message")
                if (error != null) appendLine(stackOf(error))
            }
            file.appendText(extra)
        } catch (_: Exception) {
        }
    }

    fun writeCrash(context: Context, error: Throwable, threadName: String = "unknown") {
        val version = appVersion(context)
        val logTail = try {
            ActionLog(context).lastLines(50)
        } catch (_: Exception) {
            "(action log unavailable)"
        }
        val body = buildString {
            appendLine("CTRL crash report")
            appendLine("version=$version")
            appendLine("sdk=${Build.VERSION.SDK_INT}")
            appendLine("device=${Build.MANUFACTURER} ${Build.MODEL}")
            appendLine("thread=$threadName")
            appendLine()
            appendLine(stackOf(error))
            appendLine()
            appendLine("Last 50 action-log lines:")
            appendLine(logTail)
        }
        crashFile(context).writeText(body)
    }

    fun debugLog(context: Context): String {
        val crash = readLastCrash(context) ?: "(no crash recorded)"
        val log = try {
            ActionLog(context).read()
        } catch (_: Exception) {
            "(action log unavailable)"
        }
        return buildString {
            appendLine("CTRL ${appVersion(context)}")
            appendLine("sdk=${Build.VERSION.SDK_INT} ${Build.MANUFACTURER} ${Build.MODEL}")
            appendLine()
            appendLine("== last crash ==")
            appendLine(crash)
            appendLine()
            appendLine("== action log ==")
            appendLine(log)
        }
    }

    fun appVersion(context: Context): String {
        return try {
            val info = context.packageManager.getPackageInfo(context.packageName, 0)
            val code = if (Build.VERSION.SDK_INT >= 28) info.longVersionCode else {
                @Suppress("DEPRECATION")
                info.versionCode.toLong()
            }
            "${info.versionName} ($code)"
        } catch (_: Exception) {
            "unknown"
        }
    }

    private fun stackOf(error: Throwable): String {
        val sw = StringWriter()
        error.printStackTrace(PrintWriter(sw))
        return sw.toString()
    }
}
