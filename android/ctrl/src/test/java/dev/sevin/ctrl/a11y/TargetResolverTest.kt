package dev.sevin.ctrl.a11y

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class TargetResolverTest {
    private val discordField = TargetCandidate(
        packageName = "com.discord",
        viewId = "com.discord:id/text_input",
        className = "android.widget.EditText",
        hint = "Message #unc-chat",
        bounds = Bounds(40, 1700, 900, 1800),
        editable = true,
        focused = true,
    )
    private val shifted = discordField.copy(bounds = Bounds(40, 1400, 900, 1500), focused = true)
    private val ctrlCommand = TargetCandidate(
        packageName = "dev.sevin.ctrl",
        className = "android.widget.EditText",
        hint = "Command",
        bounds = Bounds(40, 1400, 900, 1500),
        editable = true,
        focused = true,
    )

    @Test
    fun reResolvesShiftedFieldByIdentityNotExactBounds() {
        val found = TargetResolver.resolveEditable(
            discordField,
            listOf(shifted, ctrlCommand),
            "com.discord",
        )
        assertEquals("Message #unc-chat", found?.hint)
        assertEquals(1400, found?.bounds?.top)
    }

    @Test
    fun neverCrossesPackageOrPicksCtrlOverlay() {
        val found = TargetResolver.resolveEditable(
            discordField,
            listOf(ctrlCommand),
            "com.discord",
        )
        assertNull(found)
        assertNull(
            TargetResolver.resolve(ctrlCommand, listOf(ctrlCommand), "dev.sevin.ctrl", editableOnly = true),
        )
    }

    @Test
    fun iouDetectsOverlapAfterKeyboardShift() {
        val overlap = TargetResolver.iou(Bounds(0, 0, 100, 100), Bounds(10, 10, 110, 110))
        assertEquals(true, overlap > 0.6f)
    }
}
