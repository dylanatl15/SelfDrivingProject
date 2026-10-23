package dev.dylantamayo.car.server

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.assertThrows
import java.io.File

class AuthTest {
    @Test fun usersRoundTripThroughTheFile() {
        val f = File.createTempFile("users", ".txt").also { it.delete(); it.deleteOnExit() }
        Users(f).add("ann", "correct horse")
        val u = Users(f)
        assertTrue(u.check("ann", "correct horse"))
        assertFalse(u.check("ann", "wrong"))
        assertFalse(u.check("nobody", "correct horse"))
        assertFalse(f.readText().contains("correct horse"))
        assertThrows<IllegalArgumentException> { u.add("bad name!", "longenough") }
        assertThrows<IllegalArgumentException> { u.add("bob", "short") }
    }

    @Test fun sessionsAreSignedAndExpire() {
        var now = 1000L
        val s = Sessions("k".repeat(32), ttlSeconds = 60) { now }
        val c = s.issue("ann")
        assertEquals("ann", s.verify(c))
        assertNull(s.verify(c.dropLast(2) + "xx"))
        assertNull(Sessions("j".repeat(32)) { now }.verify(c))
        assertNull(s.verify("a.b"))
        assertNull(s.verify(null))
        now += 61
        assertNull(s.verify(c))
    }

    @Test fun limiterBlocksAfterTooManyFailuresThenForgets() {
        var now = 0L
        val l = LoginLimiter(max = 3, windowSeconds = 10) { now }
        repeat(3) { l.failed("1.2.3.4") }
        assertFalse(l.allowed("1.2.3.4"))
        assertTrue(l.allowed("5.6.7.8"))
        now = 11
        assertTrue(l.allowed("1.2.3.4"))
    }
}
