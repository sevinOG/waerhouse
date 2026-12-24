package dev.sevin.waerhouse

import android.content.Context

internal class ServerStore(context: Context) {
    private val prefs = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)

    fun get(): String? = prefs.getString(KEY, null)?.takeIf { it.isNotBlank() }

    fun save(url: String) {
        prefs.edit().putString(KEY, url).commit()
    }

    companion object {
        const val PREFS = "waerhouse_mobile"
        const val KEY = "server_url"
    }
}
