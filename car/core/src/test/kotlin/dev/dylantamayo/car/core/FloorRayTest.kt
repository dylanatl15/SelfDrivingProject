package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class FloorRayTest {
    private val cam = CameraView(600.0, 600.0, 320.0, 180.0, 640, 360)
    // Camera 0.12 m up, level, looking along world -Z (the identity pose looks down -Z in ARCore).
    private val level = ArPose(0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 1.0)
    // Pitched down 20 degrees about the camera's x axis.
    private val pitch = (-20.0 * PI / 180)
    private val down = ArPose(0.0, 0.12, 0.0, sin(pitch / 2), 0.0, 0.0, cos(pitch / 2))

    @Test fun levelCameraNeverSeesTheFloorAtTheCentre() {
        assertNull(FloorRay.tap(0.5, 0.5, level, cam, 0.12))
    }

    @Test fun pitchedCameraCentreHitsTheFloorAhead() {
        val p = FloorRay.tap(0.5, 0.5, down, cam, 0.12)!!
        // Ray points 20 deg below horizontal along -Z: 0.12 / tan(20 deg) metres ahead.
        assertEquals(0.12 / Math.tan(20.0 * PI / 180), -p[1], 1e-6)
        assertEquals(0.0, p[0], 1e-6)
    }

    @Test fun tapAndProjectRoundTrip() {
        for ((u, v) in listOf(0.5 to 0.8, 0.2 to 0.9, 0.8 to 0.7)) {
            val p = FloorRay.tap(u, v, down, cam, 0.12)
            assertNotNull(p)
            val back = FloorRay.project(p!![0], p[1], down, cam, 0.12)!!
            assertEquals(u, back[0], 1e-6); assertEquals(v, back[1], 1e-6)
        }
    }

    @Test fun pointsBehindTheCameraDoNotProject() {
        assertNull(FloorRay.project(0.0, 2.0, down, cam, 0.12))
    }

    @Test fun leftOfCentreIsLeftOnTheFloor() {
        // World -X is to the left of a camera looking down -Z.
        val p = FloorRay.tap(0.2, 0.9, down, cam, 0.12)!!
        assert(p[0] < 0)
    }
}
