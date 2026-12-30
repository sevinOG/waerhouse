package dev.sevin.ctrl

import android.app.Application
import android.content.Context
import dev.sevin.ctrl.a11y.TargetResolver
import dev.sevin.ctrl.safety.CrashReporter

/**
 * Process-wide CTRL runtime. The Waerhouse Application installs this; CTRL is
 * no longer its own launcher app.
 */
class CtrlApp private constructor(val app: Application) {
    lateinit var runtime: CtrlRuntime
        private set

    fun onTrimMemory(level: Int) {
        if (this::runtime.isInitialized) {
            runtime.engines.onLowMemory(level)
        }
    }

    companion object {
        lateinit var instance: CtrlApp
            private set

        val installed: Boolean
            get() = this::instance.isInitialized

        fun install(application: Application) {
            if (installed) return
            val holder = CtrlApp(application)
            instance = holder
            TargetResolver.bindHostPackage(application.packageName)
            CrashReporter.install(application)
            holder.runtime = CtrlRuntime(application)
        }

        fun install(context: Context) {
            val app = context.applicationContext as? Application
                ?: error("CTRL needs an Application context")
            install(app)
        }
    }
}
