package dev.sevin.waerhouse

import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.os.SystemClock
import android.webkit.WebView
import androidx.test.core.app.ApplicationProvider
import androidx.test.espresso.Espresso
import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.action.ViewActions.click
import androidx.test.espresso.action.ViewActions.closeSoftKeyboard
import androidx.test.espresso.action.ViewActions.replaceText
import androidx.test.espresso.assertion.ViewAssertions.matches
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withId
import androidx.test.espresso.matcher.ViewMatchers.withText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.hamcrest.Matchers.containsString
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit

@RunWith(AndroidJUnit4::class)
class ShellScreenshotTest {
    @Test
    fun firstRunErrorAndLoadedPage() {
        val context = ApplicationProvider.getApplicationContext<Context>()
        context.getSharedPreferences(ServerStore.PREFS, Context.MODE_PRIVATE)
            .edit()
            .clear()
            .commit()

        // Launch the shell directly. ActivityScenario goes through an empty
        // trampoline activity, and on Android 12+ that trampoline's splash
        // screen keeps window focus so Espresso never sees this screen.
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        instrumentation.uiAutomation.executeShellCommand("settings put secure autofill_service null").close()
        val intent = Intent(instrumentation.targetContext, MainActivity::class.java).apply {
            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
        }
        val activity = instrumentation.startActivitySync(intent) as MainActivity
        try {
            waitForWindowFocus(activity)
            waitFor(withText(R.string.test_connection))
            onView(withId(R.id.server_url)).check(matches(withText(ServerUrlPolicy.DEFAULT_URL)))
            onView(withId(R.id.server_url)).perform(closeSoftKeyboard())
            SystemClock.sleep(400)
            shot(context, "01-first-run")

            onView(withId(R.id.local_model)).perform(click())
            waitFor(withText("Local model"))
            SystemClock.sleep(400)
            shot(context, "05-local-model")
            // Local model is its own activity on top of the shell, so Back has to go
            // to the foreground activity, the way a user's Back press does. Sending it
            // to MainActivity's dispatcher ran the setup screen's Back instead, which
            // finishes the shell on first run and leaves Local model on screen.
            Espresso.pressBack()
            waitFor(withText(R.string.test_connection))

            onView(withId(R.id.server_url)).perform(replaceText("http://127.0.0.1:1"), closeSoftKeyboard())
            onView(withId(R.id.save_open)).perform(click())
            waitFor(withText(R.string.error_title))
            onView(withText(R.string.error_body)).check(matches(isDisplayed()))
            SystemClock.sleep(400)
            shot(context, "02-error")

            onView(withId(R.id.status_change_server)).perform(click())
            onView(withId(R.id.server_url)).perform(replaceText("http://127.0.0.1:8765"), closeSoftKeyboard())
            onView(withId(R.id.test_connection)).perform(click())
            waitFor(org.hamcrest.Matchers.allOf(withId(R.id.test_status), withText(containsString("Connected"))))
            onView(withId(R.id.save_open)).perform(click())
            waitForWebReady(activity)
            SystemClock.sleep(600)
            shot(context, "03-loaded")

            instrumentation.runOnMainSync { activity.openPhoneSettingsForTest() }
            waitFor(withText("Chat head"))
            SystemClock.sleep(400)
            shot(context, "04-phone-control")
        } catch (error: Throwable) {
            try {
                shot(context, "failure")
            } catch (_: Throwable) {
            }
            throw error
        } finally {
            instrumentation.runOnMainSync { activity.finish() }
        }
    }

    private fun waitForWindowFocus(activity: MainActivity) {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val deadline = SystemClock.uptimeMillis() + 20_000
        var nudged = false
        while (SystemClock.uptimeMillis() < deadline) {
            val focused = booleanArrayOf(false)
            instrumentation.runOnMainSync {
                focused[0] = activity.hasWindowFocus()
            }
            if (focused[0]) return
            if (!nudged && SystemClock.uptimeMillis() + 17_000 < deadline) {
                nudged = true
                // singleTask: this brings the existing shell forward if the
                // launcher or the splash window still has the focus.
                instrumentation.uiAutomation.executeShellCommand(
                    "am start -n dev.sevin.waerhouse/.MainActivity",
                ).close()
            }
            SystemClock.sleep(200)
        }
        fail("the shell never received window focus")
    }

    private fun waitFor(matcher: org.hamcrest.Matcher<android.view.View>) {
        val deadline = SystemClock.uptimeMillis() + 30_000
        var last: Throwable? = null
        while (SystemClock.uptimeMillis() < deadline) {
            try {
                onView(matcher).check(matches(isDisplayed()))
                return
            } catch (error: Throwable) {
                last = error
                SystemClock.sleep(250)
            }
        }
        throw last ?: AssertionError("view not shown")
    }

    private fun waitForWebReady(activity: MainActivity) {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val deadline = SystemClock.uptimeMillis() + 30_000
        while (SystemClock.uptimeMillis() < deadline) {
            val value = arrayOfNulls<String>(1)
            val latch = CountDownLatch(1)
            instrumentation.runOnMainSync {
                val web = activity.findViewById<WebView>(R.id.webview)
                if (web.visibility != android.view.View.VISIBLE) {
                    latch.countDown()
                    return@runOnMainSync
                }
                web.evaluateJavascript(
                    "document.body && document.body.dataset && document.body.dataset.ready ? document.body.dataset.ready : ''",
                ) { result ->
                    value[0] = result
                    latch.countDown()
                }
            }
            latch.await(3, TimeUnit.SECONDS)
            if (value[0]?.contains("yes") == true) return
            SystemClock.sleep(300)
        }
        fail("web app did not load")
    }

    private fun shot(context: Context, name: String) {
        val dir = File(context.filesDir, "screenshots")
        dir.mkdirs()
        val file = File(dir, "$name.png")
        val automation = InstrumentationRegistry.getInstrumentation().uiAutomation
        var bitmap: Bitmap? = null
        for (attempt in 1..5) {
            bitmap = automation.takeScreenshot()
            if (bitmap != null) break
            SystemClock.sleep(200)
        }
        val image = bitmap ?: error("screenshot $name was empty")
        FileOutputStream(file).use { image.compress(Bitmap.CompressFormat.PNG, 100, it) }
        image.recycle()
        assertTrue("screenshot $name is too small", file.length() > 1000)
    }
}
