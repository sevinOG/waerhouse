package dev.sevin.ctrl.a11y

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NodeTreeSerializerTest {
    @Test
    fun assignsShortIndicesAndKeepsActionableNodes() {
        val tree = RawNode(
            className = "android.widget.FrameLayout",
            bounds = Bounds(0, 0, 1080, 1920),
            children = listOf(
                RawNode(
                    className = "android.widget.TextView",
                    text = "Inbox",
                    bounds = Bounds(10, 10, 200, 60),
                ),
                RawNode(
                    className = "android.widget.Button",
                    text = "Send",
                    clickable = true,
                    bounds = Bounds(800, 1800, 1040, 1900),
                ),
                RawNode(
                    className = "android.widget.EditText",
                    editable = true,
                    focused = true,
                    bounds = Bounds(20, 1700, 780, 1800),
                ),
            ),
        )
        val feed = NodeTreeSerializer.serialize(tree, "com.example.mail")
        assertEquals("com.example.mail", feed.packageName)
        assertTrue(feed.json.contains("\"pkg\":\"com.example.mail\""))
        assertTrue(feed.nodes.any { it.text == "Send" && it.clickable })
        assertTrue(feed.nodes.any { it.editable && it.focused })
        assertEquals(feed.nodes.map { it.index }, feed.nodes.indices.toList())
        assertTrue(feed.json.contains("\"i\":0") || feed.nodes.isNotEmpty())
        val send = feed.nodes.first { it.text == "Send" }
        assertEquals(send, feed.node(send.index))
    }

    @Test
    fun prunesEmptyStructuralNodesAndCapsSize() {
        val children = (0 until 40).map { i ->
            RawNode(
                className = "android.view.View",
                bounds = Bounds(0, i, 10, i + 1),
            )
        } + RawNode(
            className = "android.widget.Button",
            contentDescription = "Close",
            clickable = true,
            bounds = Bounds(0, 0, 40, 40),
        )
        val tree = RawNode(className = "root", children = children)
        val feed = NodeTreeSerializer.serialize(tree, "pkg", maxNodes = 8, maxChars = 400)
        assertTrue(feed.nodes.size <= 8)
        assertTrue(feed.json.length <= 400)
        assertTrue(feed.nodes.any { it.contentDescription == "Close" })
    }

    @Test
    fun marksPasswordAndSparseFeeds() {
        val tree = RawNode(
            className = "android.widget.EditText",
            editable = true,
            password = true,
            bounds = Bounds(0, 0, 100, 40),
        )
        val feed = NodeTreeSerializer.serialize(tree, "login")
        assertTrue(feed.json.contains("\"pw\":1"))
        assertTrue(feed.nodes.single().password)
        assertTrue(feed.isSparse(6))
        assertFalse(feed.isSparse(1))
    }

    @Test
    fun emptyRootProducesEmptyFeed() {
        val feed = NodeTreeSerializer.serialize(null, "none")
        assertEquals(0, feed.nodes.size)
        assertTrue(feed.json.contains("\"n\":0"))
        assertTrue(feed.json.contains("\"locked\":0"))
        assertEquals("none", feed.packageName)
    }

    @Test
    fun blankPackageBecomesUnknown() {
        val feed = NodeTreeSerializer.serialize(null, "")
        assertEquals("unknown", feed.packageName)
        assertTrue(feed.json.contains("\"pkg\":\"unknown\""))
        assertFalse(feed.packageName.isBlank())
    }

    @Test
    fun depthCapTruncatesDeepTreesWithoutRecursing() {
        var node = RawNode(
            className = "android.widget.Button",
            text = "leaf",
            clickable = true,
            bounds = Bounds(0, 0, 10, 10),
        )
        repeat(80) { i ->
            node = RawNode(
                className = "android.view.ViewGroup",
                text = "level$i",
                bounds = Bounds(0, 0, 100, 100),
                children = listOf(node),
            )
        }
        val feed = NodeTreeSerializer.serialize(node, "discord", maxDepth = 8, maxNodes = 200, maxChars = 12_000)
        assertTrue(feed.truncated)
        assertTrue(feed.nodes.none { it.text == "leaf" })
        assertTrue(feed.nodes.any { it.text?.startsWith("level") == true })
        assertTrue(feed.nodes.size <= 200)
    }

    @Test
    fun nodeAndCharCapsAreEnforced() {
        val children = (0 until 80).map { i ->
            RawNode(
                className = "android.widget.Button",
                text = "Item $i with a fairly long label for Discord-like rows",
                clickable = true,
                bounds = Bounds(0, i * 20, 400, i * 20 + 18),
            )
        }
        val tree = RawNode(className = "root", children = children)
        val feed = NodeTreeSerializer.serialize(tree, "pkg", maxNodes = 12, maxChars = 500, maxDepth = 40)
        assertTrue(feed.nodes.size <= 12)
        assertTrue(feed.json.length <= 500)
        assertTrue(feed.truncated)
    }
}
