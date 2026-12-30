package dev.sevin.ctrl.agent

import dev.sevin.ctrl.a11y.Bounds
import dev.sevin.ctrl.a11y.IndexedNode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RiskyActionClassifierTest {
    private fun node(
        text: String? = null,
        desc: String? = null,
        password: Boolean = false,
    ) = IndexedNode(
        index = 1,
        className = "Button",
        text = text,
        contentDescription = desc,
        viewId = null,
        bounds = Bounds(0, 0, 10, 10),
        clickable = true,
        editable = password,
        scrollable = false,
        checked = null,
        focused = false,
        password = password,
    )

    @Test
    fun sendPayDeleteUninstallAndPermissionNeedConfirm() {
        val send = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node("Send"))
        assertEquals(RiskKind.SEND, send.kind)
        assertTrue(send.requiresConfirm)

        val pay = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node("Checkout"))
        assertEquals(RiskKind.PAY, pay.kind)

        val delete = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node(desc = "Delete chat"))
        assertEquals(RiskKind.DELETE, delete.kind)

        val uninstall = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node("Uninstall"))
        assertEquals(RiskKind.UNINSTALL, uninstall.kind)

        val perm = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node("Allow"))
        assertEquals(RiskKind.PERMISSION, perm.kind)

        val settings = RiskyActionClassifier.classify(ToolCall.OpenApp("com.android.settings"), null)
        assertEquals(RiskKind.PERMISSION, settings.kind)
    }

    @Test
    fun passwordTypingIsBlocked() {
        val decision = RiskyActionClassifier.classify(
            ToolCall.TypeText("secret", index = 1),
            node(password = true),
        )
        assertEquals(RiskKind.PASSWORD, decision.kind)
        assertTrue(decision.blocked)
        assertFalse(decision.requiresConfirm)
    }

    @Test
    fun ordinaryTapIsSafe() {
        val decision = RiskyActionClassifier.classify(ToolCall.Tap(index = 1), node("Inbox"))
        assertEquals(RiskKind.NONE, decision.kind)
        assertFalse(decision.requiresConfirm)
        assertFalse(decision.blocked)
    }
}
