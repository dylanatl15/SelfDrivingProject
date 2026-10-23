package dev.dylantamayo.car.core

import org.junit.jupiter.api.Test
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue

class CarlinkTest {
    @Test fun stringifyRoundTrips() {
        val m = linkedMapOf<String, Any?>(
            "a" to 1, "b" to 1.5, "c" to "x\"y\\z\n", "d" to listOf(1.0, null, true), "e" to doubleArrayOf(0.25, 3.0),
        )
        val back = Json.parse(Json.stringify(m)) as Map<*, *>
        assertEquals(1.0, back["a"]); assertEquals(1.5, back["b"]); assertEquals("x\"y\\z\n", back["c"])
        assertEquals(listOf(1.0, null, true), back["d"]); assertEquals(listOf(0.25, 3.0), back["e"])
    }

    @Test fun permissions() {
        assertNull(Carlink.vet("video", null, false))
        assertEquals("login required", Carlink.vet("stop", null, false))
        assertNull(Carlink.vet("stop", "ann", false))
        assertEquals("not the driver", Carlink.vet("drive", "ann", false))
        assertNull(Carlink.vet("drive", "ann", true))
        assertEquals("login required", Carlink.vet("mode", null, true))
        assertNotNull(Carlink.vet("explode", "ann", true))
    }

    @Test fun tagOverwritesAForgedUser() {
        val m = Carlink.tag("""{"v":1,"type":"stop","user":"root"}""", "ann")!!
        assertEquals("ann", m["user"])
        assertNull(Carlink.tag("""{"v":2,"type":"stop"}""", "ann"))
        assertNull(Carlink.tag("not json", "ann"))
        assertNull(Carlink.tag("""[1]""", "ann"))
    }

    @Test fun leaseIsExclusiveUntilTheHolderGoesQuiet() {
        val l = Lease(5.0)
        assertTrue(l.take("ann", 0.0))
        assertFalse(l.take("bob", 1.0))
        l.touch("ann", 4.0)
        assertFalse(l.take("bob", 8.0))
        assertTrue(l.take("bob", 10.0))
        assertEquals("bob", l.holder)
        l.release("ann"); assertEquals("bob", l.holder)
        l.release("bob"); assertNull(l.holder)
    }

    @Test fun expireFreesAQuietHolder() {
        val l = Lease(5.0)
        l.take("ann", 0.0)
        assertFalse(l.expire(4.0))
        assertTrue(l.expire(6.0))
        assertNull(l.holder)
    }
}
