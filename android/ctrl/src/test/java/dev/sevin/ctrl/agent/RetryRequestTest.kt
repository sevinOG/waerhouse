package dev.sevin.ctrl.agent

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class RetryRequestTest {
    @Test
    fun detectsRetryPhrases() {
        assertTrue(RetryRequest.isRetry("try again"))
        assertTrue(RetryRequest.isRetry("Try again."))
        assertTrue(RetryRequest.isRetry("retry"))
        assertTrue(RetryRequest.isRetry("please try again"))
        assertTrue(RetryRequest.isRetry("continue"))
        assertTrue(RetryRequest.isRetry("Continue."))
        assertTrue(RetryRequest.isRetry("keep going"))
        assertFalse(RetryRequest.isRetry("open Discord and try the send button"))
        assertFalse(RetryRequest.isRetry("what's broken on your end?"))
    }

    @Test
    fun resumesPreviousRequest() {
        assertEquals(
            "open Discord #unc-chat",
            RetryRequest.resolve("try again", "open Discord #unc-chat"),
        )
        assertEquals("open Settings", RetryRequest.resolve("open Settings", "old request"))
        assertEquals("try again", RetryRequest.resolve("try again", ""))
    }
}
