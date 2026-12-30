package dev.sevin.waerhouse

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.LayoutInflater
import android.view.View
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import dev.sevin.ctrl.R as CtrlR
import dev.sevin.ctrl.overlay.ChatAvatars
import dev.sevin.ctrl.phone.PhoneRunGate
import dev.sevin.ctrl.ui.SettingsActivity
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.io.File
import java.io.FileOutputStream

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], qualifiers = "w411dp-h891dp-xxhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class UiScreenshotTest {
    @Test
    fun localChipOnShell() {
        val activity = Robolectric.buildActivity(MainActivity::class.java).setup().get()
        activity.findViewById<View>(R.id.setup_group).visibility = View.GONE
        activity.findViewById<View>(R.id.status_group).visibility = View.GONE
        activity.findViewById<View>(R.id.webview).visibility = View.VISIBLE
        val chip = activity.findViewById<View>(R.id.local_chip)
        chip.visibility = View.VISIBLE
        chip.bringToFront()
        shot(activity.window.decorView, "local-chip")
    }

    @Test
    fun settingsScreen() {
        val activity = Robolectric.buildActivity(SettingsActivity::class.java).setup().get()
        shot(activity.window.decorView, "settings-chat-head")
        val scroll = activity.findViewById<View>(CtrlR.id.settingsScroll)
        scroll.scrollTo(0, 1400)
        shot(activity.window.decorView, "settings-phone-control")
        scroll.scrollTo(0, 4000)
        shot(activity.window.decorView, "settings-phone-control-end")
    }

    @Test
    fun launcherIcons() {
        val context = RuntimeEnvironment.getApplication()
        shot(iconPlate(context, round = false, themed = false), "launcher-icon-android", width = 432, height = 432)
        shot(iconPlate(context, round = true, themed = false), "launcher-icon-round-android", width = 432, height = 432)
        shot(iconPlate(context, round = true, themed = true), "launcher-icon-themed-android", width = 432, height = 432)
    }

    @Test
    fun chatHeadCollapsedExpandedAndRunning() {
        val context = RuntimeEnvironment.getApplication()
        val inflater = LayoutInflater.from(context)
        val collapsed = stage(context)
        val bubble = inflater.inflate(CtrlR.layout.overlay_chat_head, collapsed, false)
        collapsed.addView(bubble)
        shot(collapsed, "chat-head-collapsed", width = 420, height = 220)

        val expanded = stage(context)
        val row = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        row.addView(inflater.inflate(CtrlR.layout.overlay_chat_head, row, false))
        val bar = inflater.inflate(CtrlR.layout.overlay_agent_bar, row, false)
        val heads = bar.findViewById<LinearLayout>(CtrlR.id.agentRow)
        listOf("Ada", "Bea", "Cy").forEachIndexed { index, name ->
            val head = inflater.inflate(CtrlR.layout.overlay_agent_head, heads, false)
            val image = head.findViewById<ImageView>(CtrlR.id.headAvatar)
            image.contentDescription = name
            ChatAvatars.preview("shot-$index", swatch(index))
            ChatAvatars.show(image, "shot-$index", null)
            heads.addView(head)
        }
        row.addView(bar)
        expanded.addView(row)
        shot(expanded, "chat-head-expanded", width = 720, height = 240)

        PhoneRunGate.begin("shot-0", "chat")
        val running = stage(context)
        val runRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        val runBubble = inflater.inflate(CtrlR.layout.overlay_chat_head, runRow, false)
        runBubble.findViewById<View>(CtrlR.id.runRing).visibility = View.VISIBLE
        val badge = runBubble.findViewById<ImageView>(CtrlR.id.runBadge)
        badge.visibility = View.VISIBLE
        ChatAvatars.show(badge, "shot-0", null)
        runRow.addView(runBubble)
        val runBar = inflater.inflate(CtrlR.layout.overlay_agent_bar, runRow, false)
        val runHeads = runBar.findViewById<LinearLayout>(CtrlR.id.agentRow)
        listOf(0, 1, 2).forEach { index ->
            val head = inflater.inflate(CtrlR.layout.overlay_agent_head, runHeads, false)
            ChatAvatars.show(head.findViewById(CtrlR.id.headAvatar), "shot-$index", null)
            if (index == 0) head.findViewById<View>(CtrlR.id.headRing).visibility = View.VISIBLE
            runHeads.addView(head)
        }
        runBar.findViewById<View>(CtrlR.id.btnBarStop).visibility = View.VISIBLE
        runRow.addView(runBar)
        running.addView(runRow)
        shot(running, "chat-head-running", width = 980, height = 260)
        PhoneRunGate.finish("shot-0")
    }

    private fun iconPlate(context: android.content.Context, round: Boolean, themed: Boolean): FrameLayout {
        val plate = FrameLayout(context)
        plate.setBackgroundColor(Color.parseColor("#3A4154"))
        val background = android.graphics.drawable.GradientDrawable().apply {
            shape = if (round) android.graphics.drawable.GradientDrawable.OVAL else android.graphics.drawable.GradientDrawable.RECTANGLE
            setColor(Color.parseColor(if (themed) "#2E2840" else "#0B0D13"))
        }
        val foreground = context.getDrawable(
            if (themed) dev.sevin.waerhouse.R.drawable.ic_launcher_monochrome
            else dev.sevin.waerhouse.R.drawable.ic_launcher_foreground,
        )
        val layer = android.graphics.drawable.LayerDrawable(arrayOf(background, foreground))
        val image = ImageView(context).apply {
            setImageDrawable(layer)
            scaleType = ImageView.ScaleType.FIT_CENTER
        }
        plate.addView(image, FrameLayout.LayoutParams(432, 432, android.view.Gravity.CENTER))
        if (themed) foreground?.setTint(Color.parseColor("#D8CCFF"))
        return plate
    }

    private fun stage(context: android.content.Context): FrameLayout {
        return FrameLayout(context).apply {
            setBackgroundColor(Color.parseColor("#0B0D13"))
            setPadding(32, 32, 32, 32)
        }
    }

    private fun swatch(index: Int): Bitmap {
        val bitmap = Bitmap.createBitmap(64, 64, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)
        paint.color = intArrayOf(Color.parseColor("#8B5CF6"), Color.parseColor("#34D399"), Color.parseColor("#F59E0B"))[index]
        canvas.drawCircle(32f, 32f, 32f, paint)
        return bitmap
    }

    private fun shot(view: View, name: String, width: Int = 0, height: Int = 0) {
        val width = if (width > 0) width else if (view.width > 0) view.width else 1080
        val height = if (height > 0) height else if (view.height > 0) view.height else 1920
        view.measure(
            View.MeasureSpec.makeMeasureSpec(width, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(height, View.MeasureSpec.EXACTLY),
        )
        view.layout(0, 0, width, height)
        val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        view.draw(Canvas(bitmap))
        val dir = File(System.getenv("SCREENSHOT_DIR") ?: "/opt/cursor/artifacts")
        dir.mkdirs()
        val file = File(dir, "$name.png")
        FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
        assertTrue("$name screenshot is too small", file.length() > 1000)
    }
}
