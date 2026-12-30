package dev.sevin.ctrl.inference

import dev.sevin.ctrl.provider.ProviderId

enum class FallbackMode(val storageKey: String, val label: String) {
    AUTO("auto", "Auto"),
    ALWAYS_LOCAL("always", "Always local"),
    NEVER("never", "Never");

    companion object {
        fun fromStorage(value: String?): FallbackMode =
            entries.firstOrNull { it.storageKey == value } ?: AUTO
    }
}

data class FallbackDecision(
    val provider: ProviderId,
    val usingLocal: Boolean,
    val reason: String,
)

/**
 * Chooses the Waerhouse PC or the on-device model.
 * Cloud providers stay on the provider the user picked.
 */
object FallbackSwitcher {
    fun decide(
        selected: ProviderId,
        mode: FallbackMode,
        serverReachable: Boolean,
        localReady: Boolean,
    ): FallbackDecision {
        if (selected != ProviderId.WAERHOUSE && selected != ProviderId.LOCAL) {
            return FallbackDecision(selected, false, "selected provider")
        }
        if (selected == ProviderId.LOCAL || mode == FallbackMode.ALWAYS_LOCAL) {
            return if (localReady) {
                FallbackDecision(ProviderId.LOCAL, true, "local model")
            } else {
                FallbackDecision(ProviderId.LOCAL, false, "local model missing")
            }
        }
        if (mode == FallbackMode.NEVER) {
            return FallbackDecision(ProviderId.WAERHOUSE, false, "fallback off")
        }
        if (serverReachable) {
            return FallbackDecision(ProviderId.WAERHOUSE, false, "server reachable")
        }
        return if (localReady) {
            FallbackDecision(ProviderId.LOCAL, true, "server unreachable")
        } else {
            FallbackDecision(ProviderId.WAERHOUSE, false, "server unreachable, no local model")
        }
    }
}

/** While a local run is active, recheck the PC on an interval instead of every step. */
object FallbackProbe {
    const val LOCAL_RECHECK_MS = 15_000L

    fun shouldProbe(usingLocal: Boolean, msSinceLastProbe: Long): Boolean {
        if (!usingLocal) return true
        return msSinceLastProbe >= LOCAL_RECHECK_MS
    }
}
