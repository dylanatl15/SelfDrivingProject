package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Test
import java.util.concurrent.ConcurrentLinkedQueue

class CarBridgeTest {
    private var clock = 0.0
    private val scene = object : BridgeScene {
        override fun now() = clock
        override fun tapToFloor(u: Double, v: Double, frameT: Long) = if (v < 0.5) null else doubleArrayOf(2.0 * u, 1.0)
        override fun carToFloor(dx: Double, dy: Double) = doubleArrayOf(10 + dx, dy)
        override fun floorToImage(x: Double, y: Double) = doubleArrayOf(x / 4, 0.8)
    }
    private val q = ConcurrentLinkedQueue<Request>()
    private val b = CarBridge(q, scene)

    private fun send(type: String, user: String?, vararg f: Pair<String, Any?>): List<String> {
        val m = linkedMapOf<String, Any?>("v" to 1, "type" to type, "user" to user).also { it.putAll(f) }
        return b.onMessage(Json.stringify(m))
    }
    private fun cs(mode: Mode = Mode.MANUAL, goals: List<DoubleArray> = emptyList()) = ControlState(
        1.0, mode, Source.WEB, "", true, true, false, 0.1, 0.2, Did.PASSED, null, goals, true, 0, 0.01, 0.3, 33.0,
    )

    @Test fun loggedOutCannotDrive() {
        val out = send("drive", null, "steer" to 0.5, "throttle" to 0.5)
        assertTrue(q.isEmpty()); assertTrue(out.isEmpty())
    }

    @Test fun driverNeedsTheLease() {
        val out = send("drive", "ann", "steer" to 0.5, "throttle" to 0.5)
        assertTrue(q.isEmpty()); assertTrue(out[0].contains("not the driver"))
        send("lease", "ann", "take" to true)
        send("drive", "ann", "steer" to 0.5, "throttle" to 0.25)
        val d = q.poll() as Request.Drive
        assertEquals(0.5, d.steer); assertEquals(0.25, d.throttle)
        assertTrue(q.poll() is Request.WebHeartbeat)
    }

    @Test fun webModeNamesAreUpperCase() {
        send("lease", "ann", "take" to true)
        send("mode", "ann", "want" to "MANUAL"); assertTrue(q.poll() is Request.WebManual)
        send("mode", "ann", "want" to "AUTO"); assertTrue(q.poll() is Request.WebAuto)
        send("mode", "ann", "want" to "STOPPED"); assertTrue(q.poll() is Request.Stop)
    }

    @Test fun anyLoggedInUserCanStop() {
        send("stop", "bob"); assertTrue(q.poll() is Request.Stop)
    }

    @Test fun secondUserWaitsForTheLease() {
        send("lease", "ann", "take" to true)
        assertTrue(send("lease", "bob", "take" to true)[0].contains("refused"))
        clock = 6.0
        assertTrue(send("lease", "bob", "take" to true)[0].contains("bob"))
        assertEquals("bob", b.driver)
    }

    @Test fun tapMakesAGoalAndOffFloorIsRefused() {
        send("lease", "ann", "take" to true)
        send("goal", "ann", "tap" to mapOf("u" to 0.5, "v" to 0.9, "frame_t" to 1000))
        val g = q.poll() as Request.Goal
        assertEquals(1.0, g.x); assertEquals(1.0, g.y)
        assertTrue(send("goal", "ann", "tap" to mapOf("u" to 0.5, "v" to 0.1, "frame_t" to 1))[0].contains("not on the floor"))
        assertTrue(q.isEmpty())
    }

    @Test fun floorGoalIsCarRelative() {
        send("lease", "ann", "take" to true)
        send("goal", "ann", "floor" to mapOf("dx" to 2.0, "dy" to -1.0))
        val g = q.poll() as Request.Goal
        assertEquals(12.0, g.x); assertEquals(-1.0, g.y)
    }

    @Test fun hubControlMessages() {
        send("video_want", null, "h264" to true, "jpeg" to false)
        assertEquals(Pair(true, false), b.videoWanted)
        send("keyframe", null); assertTrue(b.keyframeRequested)
        send("users", null, "users" to mapOf("ann" to "hash"))
        assertEquals(mapOf("ann" to "hash"), b.users)
    }

    @Test fun stateCarriesDriverGoalsAndModeEvents() {
        send("lease", "ann", "take" to true)
        val out = b.state(cs(Mode.AUTO, listOf(doubleArrayOf(2.0, 0.0, -1.0))))
        val s = Json.parse(out[0]) as Map<*, *>
        assertEquals("AUTO", s["mode"]); assertEquals("ann", s["driver"])
        val g = (s["goals"] as List<*>)[0] as Map<*, *>
        assertEquals(2.0, g["x"]); assertEquals(1.0, g["y"]); assertEquals(0.5, g["u"])
        assertTrue(out[1].contains("\"mode\""))
        assertEquals(1, b.state(cs(Mode.AUTO)).size)
    }

    @Test fun arrivalIsReported() {
        b.state(cs(Mode.AUTO, listOf(doubleArrayOf(1.0, 0.0, 0.0))))
        val out = b.state(cs(Mode.STOPPED))
        assertTrue(out.any { it.contains("arrived") })
    }

    @Test fun mapFrame() {
        val m = Json.parse(b.map(cs(), Extras(pose = Triple(1.0, 2.0, 0.5)))) as Map<*, *>
        assertEquals("map", m["type"]); assertFalse((m["pose"] as Map<*, *>).isEmpty())
    }
}
