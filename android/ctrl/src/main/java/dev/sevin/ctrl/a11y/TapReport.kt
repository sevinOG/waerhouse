package dev.sevin.ctrl.a11y

object TapReport {
    fun stale(index: Int): String = "tap $index failed: stale index"

    fun notClickableAncestor(index: Int): String =
        "tap $index failed: not clickable; clickable ancestor tap failed"

    fun notClickableBounds(index: Int): String =
        "tap $index failed: not clickable; bounds center tap failed"

    fun gesture(index: Int): String = "tap $index failed: gesture dispatch failed"

    fun ancestorOk(index: Int): String = "ok (tap $index not clickable; tapped clickable ancestor)"

    fun boundsOk(index: Int): String = "ok (tap $index not clickable; tapped bounds center)"
}
