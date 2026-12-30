package dev.sevin.waerhouse

import android.app.Application
import android.content.ComponentCallbacks2
import dev.sevin.ctrl.CtrlApp
import dev.sevin.ctrl.HostBridge

class WaerhouseApp : Application() {
    override fun onCreate() {
        super.onCreate()
        val store = ServerStore(this)
        HostBridge.serverOrigin = { store.get().orEmpty() }
        HostBridge.pairingToken = { store.token().orEmpty() }
        CtrlApp.install(this)
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW && CtrlApp.installed) {
            CtrlApp.instance.onTrimMemory(level)
        }
    }
}
