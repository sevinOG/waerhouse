package dev.sevin.waerhouse

/**
 * Padding that keeps the page below a display cutout and above the navigation
 * bar and the soft keyboard.
 *
 * The status bar is hidden, so it is not included unless Android shows it again
 * (the keyboard often does). Edge-to-edge and immersive mode ignore
 * adjustResize, so the IME inset has to become bottom padding. That padding is
 * applied to the root, which shrinks the WebView; padding the WebView itself
 * does not move the page. The keyboard height already covers the nav bar, so
 * the two are not added. A visible keyboard that reports no IME height is the
 * legacy adjustResize case: the window already moved, and the nav inset must
 * not lift the composer a second time.
 */
internal data class ShellPadding(
    val left: Int,
    val top: Int,
    val right: Int,
    val bottom: Int,
)

internal fun shellContentPadding(
    cutoutLeft: Int,
    cutoutTop: Int,
    cutoutRight: Int,
    cutoutBottom: Int,
    navLeft: Int,
    navRight: Int,
    navBottom: Int,
    imeVisible: Boolean,
    imeBottom: Int = 0,
    statusTop: Int = 0,
    statusVisible: Boolean = false,
): ShellPadding {
    val bottom = when {
        imeBottom > 0 -> maxOf(cutoutBottom, navBottom, imeBottom)
        imeVisible -> cutoutBottom
        else -> maxOf(cutoutBottom, navBottom)
    }
    val top = if (statusVisible) maxOf(cutoutTop, statusTop) else cutoutTop
    return ShellPadding(
        left = maxOf(cutoutLeft, navLeft),
        top = top,
        right = maxOf(cutoutRight, navRight),
        bottom = bottom,
    )
}
