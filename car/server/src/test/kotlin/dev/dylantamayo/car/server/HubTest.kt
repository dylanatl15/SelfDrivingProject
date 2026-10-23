package dev.dylantamayo.car.server

import dev.dylantamayo.car.core.Json
import kotlinx.coroutines.channels.Channel
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

private fun <T> Channel<T>.drain(): List<T> = buildList { while (true) add(tryReceive().getOrNull() ?: break) }
private fun List<Out>.texts() = filterIsInstance<Out.Text>().map { Json.parse(it.text) as Map<*, *> }
private fun frame(kind: Int, n: Int = 20) = ByteArray(n).also { it[0] = kind.toByte() }

class HubTest {
    private fun carUp(h: Hub) = Channel<String>(64).also { h.carConnected(it) }
    private val state = """{"v":1,"type":"state","driver":"ann","mode":"MANUAL"}"""

    @Test fun logoutViewerCannotSendControl() {
        val h = Hub(); val car = carUp(h)
        val v = h.addViewer(null)!!
        car.drain()
        assertEquals("login required", h.fromViewer(v, """{"v":1,"type":"stop"}"""))
        assertTrue(car.drain().isEmpty())
        assertEquals("refused", v.out.drain().texts().last()["kind"])
    }

    @Test fun driverMessagesNeedTheLeaseAndCarryTheUser() {
        val h = Hub(); val car = carUp(h)
        val ann = h.addViewer("ann")!!; val bob = h.addViewer("bob")!!
        car.drain()
        assertEquals("not the driver", h.fromViewer(ann, """{"v":1,"type":"drive","seq":1,"steer":0,"throttle":0}"""))
        h.fromCar(state)
        assertNull(h.fromViewer(ann, """{"v":1,"type":"drive","seq":1,"steer":0,"throttle":0.2,"user":"bob"}"""))
        assertEquals("not the driver", h.fromViewer(bob, """{"v":1,"type":"mode","want":"AUTO"}"""))
        val sent = car.drain().map { Json.parse(it) as Map<*, *> }
        assertEquals(listOf("ann"), sent.map { it["user"] })
    }

    @Test fun newViewerGetsHelloAndLatestState() {
        val h = Hub(); carUp(h)
        h.fromCar("""{"v":1,"type":"hello","car":"car1"}""")
        h.fromCar(state)
        val v = h.addViewer(null)!!
        assertEquals(listOf("hello", "state", "session"), v.out.drain().texts().map { it["type"] })
    }

    @Test fun videoGoesOnlyToWhoMaySeeIt() {
        val h = Hub(); carUp(h)
        val anon = h.addViewer(null)!!; val ann = h.addViewer("ann")!!
        anon.out.drain(); ann.out.drain()
        h.videoFromCar(frame(1)); h.videoFromCar(frame(2)); h.videoFromCar(frame(3))
        assertEquals(0, anon.out.drain().size)
        assertEquals(3, ann.out.drain().size)
        // Only the driver may flip it, and the phone announces the result.
        h.fromCar("""{"v":1,"type":"public","viewing":true}""")
        h.videoFromCar(frame(2)); h.videoFromCar(frame(3))
        assertEquals(2, anon.out.drain().filterIsInstance<Out.Bin>().size)
    }

    @Test fun lateJoinerWaitsForAKeyframe() {
        val h = Hub(); carUp(h)
        val v = h.addViewer("ann")!!; v.out.drain()
        h.videoFromCar(frame(3))
        assertEquals(0, v.out.drain().size)
        h.videoFromCar(frame(1)); h.videoFromCar(frame(2)); h.videoFromCar(frame(3))
        assertEquals(3, v.out.drain().size)
    }

    @Test fun slowViewerSkipsDeltasAndAsksForAKeyframe() {
        val h = Hub(); val car = carUp(h)
        val slow = h.addViewer("ann")!!
        slow.out.drain()
        h.videoFromCar(frame(1)); h.videoFromCar(frame(2))
        repeat(200) { h.videoFromCar(frame(3)) }
        assertFalse(slow.out.isClosedForSend)
        car.drain()
        slow.out.drain()
        h.videoFromCar(frame(3))
        assertEquals(0, slow.out.drain().size)
        h.videoFromCar(frame(2))
        assertEquals(1, slow.out.drain().size)
    }

    @Test fun jpegViewersGetJpegOnlyAndCarIsToldWhatIsWanted() {
        val h = Hub(); val car = carUp(h)
        val v = h.addViewer("ann")!!
        h.fromViewer(v, """{"v":1,"type":"video","format":"jpeg"}""")
        v.out.drain()
        h.videoFromCar(frame(2)); h.videoFromCar(frame(4))
        assertEquals(1, v.out.drain().size)
        val wants = car.drain().map { Json.parse(it) as Map<*, *> }.filter { it["type"] == "video_want" }
        assertEquals(false, wants.last()["h264"]); assertEquals(true, wants.last()["jpeg"])
    }

    @Test fun driverLeavingReleasesTheLease() {
        val h = Hub(); val car = carUp(h)
        val ann = h.addViewer("ann")!!
        h.fromCar(state); car.drain()
        h.removeViewer(ann)
        val m = car.drain().map { Json.parse(it) as Map<*, *> }.single { it["type"] == "lease" }
        assertEquals(false, m["take"]); assertEquals("ann", m["user"])
    }

    @Test fun offlineCarRefusesControl() {
        val h = Hub()
        val ann = h.addViewer("ann")!!
        assertEquals("car offline", h.fromViewer(ann, """{"v":1,"type":"stop"}"""))
    }

    @Test fun viewerCapIsEnforced() {
        val h = Hub(maxViewers = 2)
        assertNotNull(h.addViewer(null)); assertNotNull(h.addViewer(null)); assertNull(h.addViewer(null))
    }
}
