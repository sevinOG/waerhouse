package dev.sevin.ctrl.inference

/** One-time switch of existing installs onto the CPU backend. Vulkan stays selectable afterwards. */
object BackendMigration {
    const val FLAG = "local_backend_cpu_v1"

    fun migratedBackend(alreadyMigrated: Boolean, current: String?): String {
        if (alreadyMigrated) return current?.ifBlank { "cpu" } ?: "cpu"
        return "cpu"
    }
}
