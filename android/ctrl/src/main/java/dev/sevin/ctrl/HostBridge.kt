package dev.sevin.ctrl

/**
 * Values the Waerhouse shell already stores: the PC origin and the pairing token.
 * CTRL reads these when the Waerhouse provider has no override URL or key.
 */
object HostBridge {
    @Volatile
    var serverOrigin: () -> String = { "" }

    @Volatile
    var pairingToken: () -> String = { "" }

    @Volatile
    var currentAgentId: String = ""

    @Volatile
    var currentChatId: String = ""

    fun origin(): String = serverOrigin().trim().trimEnd('/')

    fun token(): String = pairingToken().trim()
}
