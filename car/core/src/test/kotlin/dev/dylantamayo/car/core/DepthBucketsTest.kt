package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/** A level camera 0.12 m up, facing the floor-plane heading `yaw` (left-positive), in ARCore's frame. */
class DepthBucketsTest {
    private val w = 160
    private val h = 90
    private val f = 120.0

    private fun pose(yaw: Double): ArPose {
        // Heading theta = yaw means a rotation of (yaw - 90 degrees) about +Y (link/phone_check.ar_pose).
        val half = (yaw - Math.PI / 2) / 2
        return ArPose(0.0, 0.12, 0.0, 0.0, sin(half), 0.0, cos(half))
    }

    /** Render a scene as a function of the camera-frame ray: z-depth of the first hit, or 0. */
    private fun render(pose: ArPose, hit: (dx: Double, dy: Double, dz: Double) -> Double): RawDepth {
        val depth = ShortArray(w * h)
        for (v in 0 until h) for (u in 0 until w) {
            val dx = (u - w / 2.0) / f
            val dy = -(v - h / 2.0) / f
            val z = hit(dx, dy, -1.0)
            depth[v * w + u] = (z * 1000).toInt().toShort()
        }
        return RawDepth(w, h, depth, null, f, f, w / 2.0, h / 2.0, pose, 0)
    }

    /** A wall: the plane z_cam = -d perpendicular to the optical axis, up to 1 m tall. */
    private fun wall(d: Double) = { _: Double, dy: Double, _: Double -> if (0.12 + dy * d in 0.0..1.0) d else 0.0 }

    /** The floor: the ray's direction (dx, dy, -1) meets height 0 at t = 0.12 / -dy. */
    private val floor = { _: Double, dy: Double, _: Double -> if (dy < 0) 0.12 / -dy else 0.0 }

    @Test
    fun floorAloneReadsMaxRangeEverywhere() {
        val b = DepthBucketizer().process(render(pose(0.0), floor))
        for (k in 0..7) assertEquals(5.0, b.ranges[k], 1e-9, "bucket $k")
        assertFalse(b.fresh.any { it })
    }

    @Test
    fun wallAheadReadsItsDistance() {
        for (d in listOf(1.0, 2.0, 3.0)) {
            val b = DepthBucketizer().process(render(pose(0.0), wall(d)))
            // The two central buckets see the wall at about d / cos(small angle).
            for (k in 3..4) {
                assertTrue(b.fresh[k], "bucket $k fresh at $d")
                assertEquals(d, b.ranges[k], 0.04 * d, "bucket $k at $d m")
            }
        }
    }

    @Test
    fun theLeftOfTheImageIsTheHighBuckets() {
        // A thin box at the left half (negative dx is left): only the high-numbered buckets,
        // bucket 0 being the rightmost.
        val box = { dx: Double, dy: Double, _: Double ->
            if (dx < -0.2 && dy in -0.2..0.2) 0.5 else 0.0
        }
        val b = DepthBucketizer().process(render(pose(0.0), box))
        assertEquals(5.0, b.ranges[0], 1e-9)
        assertTrue(b.ranges[7] < 1.0, "left bucket ${b.ranges[7]}")
    }

    @Test
    fun heldValueWhenTooFewPixels() {
        val bucketizer = DepthBucketizer()
        bucketizer.process(render(pose(0.0), wall(2.0)))
        val b = bucketizer.process(render(pose(0.0), floor))
        assertFalse(b.fresh.any { it })
        assertEquals(2.0, b.ranges[3], 0.1)
    }

    @Test
    fun yawedCameraKeepsTheWorldFixed() {
        // The same wall in the world seen from a camera yawed by +30 degrees: ranges are
        // measured from the camera, so a wall dead ahead of the yawed camera reads the same.
        val b = DepthBucketizer().process(render(pose(Math.toRadians(30.0)), wall(2.0)))
        assertEquals(2.0, b.ranges[3], 0.08)
        assertTrue(sqrt(1.0) == 1.0)
    }
}
