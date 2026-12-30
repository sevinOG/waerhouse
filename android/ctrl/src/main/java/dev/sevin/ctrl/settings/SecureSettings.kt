package dev.sevin.ctrl.settings

import android.content.Context
import android.content.SharedPreferences
import android.util.Log
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKeys
import dev.sevin.ctrl.HostBridge
import dev.sevin.ctrl.provider.ProviderConfig
import dev.sevin.ctrl.provider.ProviderId
import dev.sevin.ctrl.safety.CrashReporter

class SecureSettings(context: Context) {
    private val app = context.applicationContext
    private val prefs: SharedPreferences =
        app.getSharedPreferences("ctrl_settings", Context.MODE_PRIVATE)
    private val secrets: SharedPreferences = openSecrets(app)

    var onboardingDone: Boolean
        get() = prefs.getBoolean("onboarding_done", false)
        set(value) { commit(prefs.edit().putBoolean("onboarding_done", value), "onboarding_done") }

    var selectedProvider: ProviderId
        get() = ProviderId.fromStorage(prefs.getString("provider", ProviderId.WAERHOUSE.storageKey))
        set(value) { commit(prefs.edit().putString("provider", value.storageKey), "provider") }

    var screenshotsEnabled: Boolean
        get() = prefs.getBoolean("screenshots", true)
        set(value) { prefs.edit().putBoolean("screenshots", value).apply() }

    var autoApproveActions: Boolean
        get() = prefs.getBoolean("auto_approve", false)
        set(value) { prefs.edit().putBoolean("auto_approve", value).apply() }

    var autoApprovePayments: Boolean
        get() = prefs.getBoolean("auto_approve_payments", false)
        set(value) { prefs.edit().putBoolean("auto_approve_payments", value).apply() }

    var keepScreenOnWhileWorking: Boolean
        get() = prefs.getBoolean("keep_screen_on", true)
        set(value) { prefs.edit().putBoolean("keep_screen_on", value).apply() }

    var chatHeadVisible: Boolean
        get() = prefs.getBoolean("chat_head", true)
        set(value) { commit(prefs.edit().putBoolean("chat_head", value), "chat_head") }

    var chatHeadSizeDp: Int
        get() = prefs.getInt("chat_head_size", 34).coerceIn(28, 56)
        set(value) { prefs.edit().putInt("chat_head_size", value.coerceIn(28, 56)).apply() }

    var maxSteps: Int
        get() {
            migrateMaxSteps()
            return prefs.getInt("max_steps", 40).coerceIn(10, 100)
        }
        set(value) { prefs.edit().putInt("max_steps", value.coerceIn(10, 100)).apply() }

    private fun migrateMaxSteps() {
        if (prefs.getBoolean("max_steps_v015", false)) return
        val current = prefs.getInt("max_steps", 40)
        val next = if (current <= 12) 40 else current.coerceIn(10, 100)
        prefs.edit().putInt("max_steps", next).putBoolean("max_steps_v015", true).apply()
    }

    var sparseThreshold: Int
        get() = prefs.getInt("sparse_threshold", 6).coerceIn(1, 40)
        set(value) { prefs.edit().putInt("sparse_threshold", value.coerceIn(1, 40)).apply() }

    var waerhouseUrl: String
        get() = prefs.getString("waer_url", "") ?: ""
        set(value) { commit(prefs.edit().putString("waer_url", value.trim()), "waer_url") }

    var ggufUri: String
        get() = prefs.getString("gguf_uri", "") ?: ""
        set(value) { commit(prefs.edit().putString("gguf_uri", value), "gguf_uri") }

    var contextSize: Int
        get() = prefs.getInt("ctx", 4096).coerceIn(256, 8192)
        set(value) { prefs.edit().putInt("ctx", value.coerceIn(256, 8192)).apply() }

    var fallbackMode: dev.sevin.ctrl.inference.FallbackMode
        get() = dev.sevin.ctrl.inference.FallbackMode.fromStorage(prefs.getString("fallback_mode", "auto"))
        set(value) { prefs.edit().putString("fallback_mode", value.storageKey).apply() }

    var localBackend: String
        get() {
            migrateBackendIfNeeded()
            return prefs.getString("local_backend", "cpu") ?: "cpu"
        }
        set(value) { prefs.edit().putString("local_backend", value).apply() }

    private fun migrateBackendIfNeeded() {
        if (prefs.getBoolean(dev.sevin.ctrl.inference.BackendMigration.FLAG, false)) return
        val next = dev.sevin.ctrl.inference.BackendMigration.migratedBackend(
            alreadyMigrated = false,
            current = prefs.getString("local_backend", "cpu"),
        )
        prefs.edit()
            .putString("local_backend", next)
            .putBoolean(dev.sevin.ctrl.inference.BackendMigration.FLAG, true)
            .apply()
    }

    var localModelId: String
        get() = prefs.getString("local_model", "qwen3-1.7b-q4") ?: "qwen3-1.7b-q4"
        set(value) { prefs.edit().putString("local_model", value).apply() }

    var threads: Int
        get() = prefs.getInt("threads", 4).coerceIn(1, 16)
        set(value) { prefs.edit().putInt("threads", value.coerceIn(1, 16)).apply() }

    var gpuLayers: Int
        get() = prefs.getInt("gpu_layers", 99).coerceIn(0, 128)
        set(value) { prefs.edit().putInt("gpu_layers", value.coerceIn(0, 128)).apply() }

    fun apiKey(provider: ProviderId): String {
        return try {
            secrets.getString("key_${provider.storageKey}", "") ?: ""
        } catch (e: Exception) {
            Log.e(TAG, "Failed to read API key for ${provider.storageKey}", e)
            CrashReporter.note(app, "Failed to read API key for ${provider.storageKey}", e)
            ""
        }
    }

    fun setApiKey(provider: ProviderId, key: String) {
        try {
            if (!secrets.edit().putString("key_${provider.storageKey}", key.trim()).commit()) {
                Log.e(TAG, "commit() failed writing API key for ${provider.storageKey}")
                CrashReporter.note(app, "commit() failed writing API key for ${provider.storageKey}")
            }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to write API key for ${provider.storageKey}", e)
            CrashReporter.note(app, "Failed to write API key for ${provider.storageKey}", e)
        }
    }

    fun model(provider: ProviderId): String =
        prefs.getString("model_${provider.storageKey}", "") ?: ""

    fun setModel(provider: ProviderId, model: String) {
        commit(prefs.edit().putString("model_${provider.storageKey}", model.trim()), "model")
    }

    fun cachedModelsJson(provider: ProviderId): String =
        prefs.getString("models_${provider.storageKey}", "") ?: ""

    fun setCachedModelsJson(provider: ProviderId, json: String) {
        prefs.edit().putString("models_${provider.storageKey}", json).apply()
    }

    fun currentConfig(): ProviderConfig {
        val provider = selectedProvider
        val hostOrigin = HostBridge.origin()
        val resolvedUrl = waerhouseUrl.ifBlank { hostOrigin }
        val resolvedKey = if (provider == ProviderId.WAERHOUSE) {
            apiKey(provider).ifBlank { HostBridge.token() }
        } else {
            apiKey(provider)
        }
        return ProviderConfig(
            provider = provider,
            apiKey = resolvedKey,
            model = model(provider),
            baseUrl = resolvedUrl,
            ggufUri = ggufUri,
            contextSize = contextSize,
            threads = threads,
            gpuLayers = gpuLayers,
        )
    }

    private fun commit(editor: SharedPreferences.Editor, key: String) {
        try {
            if (!editor.commit()) {
                Log.e(TAG, "commit() failed for $key")
                CrashReporter.note(app, "commit() failed for $key")
            }
        } catch (e: Exception) {
            Log.e(TAG, "commit() threw for $key", e)
            CrashReporter.note(app, "commit() threw for $key", e)
        }
    }

    companion object {
        private const val TAG = "SecureSettings"

        private fun openSecrets(app: Context): SharedPreferences {
            return try {
                EncryptedSharedPreferences.create(
                    "ctrl_secrets",
                    MasterKeys.getOrCreate(MasterKeys.AES256_GCM_SPEC),
                    app,
                    EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
                    EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM,
                )
            } catch (e: Exception) {
                Log.e(TAG, "EncryptedSharedPreferences/MasterKey init failed; plain prefs and encrypted file left intact", e)
                CrashReporter.note(
                    app,
                    "EncryptedSharedPreferences/MasterKey init failed; stored keys were not wiped and plain settings were left intact",
                    e,
                )
                MemoryPrefs()
            }
        }
    }
}

/** Session-only fallback so a keystore error cannot overwrite the encrypted file. */
private class MemoryPrefs : SharedPreferences {
    private val data = mutableMapOf<String, Any?>()

    override fun getAll(): MutableMap<String, *> = data.toMutableMap()
    override fun getString(key: String?, defValue: String?): String? = data[key] as? String ?: defValue
    override fun getStringSet(key: String?, defValues: MutableSet<String>?): MutableSet<String>? =
        @Suppress("UNCHECKED_CAST")
        (data[key] as? MutableSet<String>) ?: defValues
    override fun getInt(key: String?, defValue: Int): Int = data[key] as? Int ?: defValue
    override fun getLong(key: String?, defValue: Long): Long = data[key] as? Long ?: defValue
    override fun getFloat(key: String?, defValue: Float): Float = data[key] as? Float ?: defValue
    override fun getBoolean(key: String?, defValue: Boolean): Boolean = data[key] as? Boolean ?: defValue
    override fun contains(key: String?): Boolean = data.containsKey(key)
    override fun edit(): SharedPreferences.Editor = Editor()
    override fun registerOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit
    override fun unregisterOnSharedPreferenceChangeListener(listener: SharedPreferences.OnSharedPreferenceChangeListener?) = Unit

    private inner class Editor : SharedPreferences.Editor {
        private val pending = mutableMapOf<String, Any?>()
        private val removals = mutableSetOf<String>()
        private var clearAll = false

        override fun putString(key: String?, value: String?): SharedPreferences.Editor {
            if (key != null) pending[key] = value
            return this
        }
        override fun putStringSet(key: String?, values: MutableSet<String>?): SharedPreferences.Editor {
            if (key != null) pending[key] = values
            return this
        }
        override fun putInt(key: String?, value: Int): SharedPreferences.Editor {
            if (key != null) pending[key] = value
            return this
        }
        override fun putLong(key: String?, value: Long): SharedPreferences.Editor {
            if (key != null) pending[key] = value
            return this
        }
        override fun putFloat(key: String?, value: Float): SharedPreferences.Editor {
            if (key != null) pending[key] = value
            return this
        }
        override fun putBoolean(key: String?, value: Boolean): SharedPreferences.Editor {
            if (key != null) pending[key] = value
            return this
        }
        override fun remove(key: String?): SharedPreferences.Editor {
            if (key != null) removals += key
            return this
        }
        override fun clear(): SharedPreferences.Editor {
            clearAll = true
            return this
        }
        override fun commit(): Boolean {
            apply()
            return true
        }
        override fun apply() {
            if (clearAll) data.clear()
            removals.forEach { data.remove(it) }
            data.putAll(pending)
        }
    }
}
