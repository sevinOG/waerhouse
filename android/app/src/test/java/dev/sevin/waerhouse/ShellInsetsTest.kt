package dev.sevin.waerhouse

import org.junit.Assert.assertEquals
import org.junit.Test

class ShellInsetsTest {
    @Test
    fun padsBelowTheCutoutAndAboveTheNavBar() {
        val padding = shellContentPadding(
            cutoutLeft = 0,
            cutoutTop = 80,
            cutoutRight = 0,
            cutoutBottom = 0,
            navLeft = 0,
            navRight = 0,
            navBottom = 48,
            imeVisible = false,
        )
        assertEquals(ShellPadding(0, 80, 0, 48), padding)
    }

    @Test
    fun keyboardPadsTheWebViewByTheImeHeight() {
        val padding = shellContentPadding(
            cutoutLeft = 10,
            cutoutTop = 40,
            cutoutRight = 12,
            cutoutBottom = 6,
            navLeft = 0,
            navRight = 20,
            navBottom = 48,
            imeVisible = true,
            imeBottom = 420,
        )
        // The keyboard covers the nav bar. Bottom padding is the IME height, not nav + IME.
        assertEquals(ShellPadding(10, 40, 20, 420), padding)
    }

    @Test
    fun legacyResizeDoesNotStackTheNavBar() {
        val padding = shellContentPadding(
            cutoutLeft = 0,
            cutoutTop = 0,
            cutoutRight = 0,
            cutoutBottom = 6,
            navLeft = 0,
            navRight = 0,
            navBottom = 48,
            imeVisible = true,
            imeBottom = 0,
        )
        assertEquals(ShellPadding(0, 0, 0, 6), padding)
    }

    @Test
    fun statusBarReturnsWithTheKeyboard() {
        val padding = shellContentPadding(
            cutoutLeft = 0,
            cutoutTop = 20,
            cutoutRight = 0,
            cutoutBottom = 0,
            navLeft = 0,
            navRight = 0,
            navBottom = 48,
            imeVisible = true,
            imeBottom = 300,
            statusTop = 64,
            statusVisible = true,
        )
        assertEquals(ShellPadding(0, 64, 0, 300), padding)
    }

    @Test
    fun usesTheLargerSideInset() {
        val padding = shellContentPadding(
            cutoutLeft = 30,
            cutoutTop = 0,
            cutoutRight = 4,
            cutoutBottom = 0,
            navLeft = 8,
            navRight = 24,
            navBottom = 0,
            imeVisible = false,
        )
        assertEquals(ShellPadding(30, 0, 24, 0), padding)
    }
}
