package dev.sevin.ctrl.a11y

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class SystemUiFeedTest {
    @Test
    fun detectsSystemUiPackage() {
        val feed = NodeTreeSerializer.serialize(
            RawNode(className = "TextView", text = "12:01", bounds = Bounds(0, 0, 40, 20)),
            "com.android.systemui",
        )
        assertTrue(SystemUiFeed.looksLikeSystemUiOnly(feed))
    }

    @Test
    fun chromeFeedIsNotSystemUiOnly() {
        val feed = NodeTreeSerializer.serialize(
            RawNode(
                className = "Button",
                text = "Download",
                clickable = true,
                bounds = Bounds(0, 0, 80, 40),
            ),
            "com.android.chrome",
        )
        assertFalse(SystemUiFeed.looksLikeSystemUiOnly(feed))
    }
}
