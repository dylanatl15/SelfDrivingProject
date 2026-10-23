package dev.dylantamayo.car.core

import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/** Tunables of the depth stage (docs/phone-app-plan.md 7.4). The defaults are the plan's bench starting values. */
data class DepthParams(
    val nBuckets: Int = 8,
    val fovRad: Double = Math.toRadians(69.0),
    val minRange: Double = 0.15,
    val maxRange: Double = 5.0,
    val confMin: Int = 128,
    val minPixels: Int = 5,
    val quantile: Double = 0.05,
    val hMax: Double = 0.40,
    val hMinBase: Double = 0.04,
    val hMinPerM: Double = 0.03,
    /** Lens height above the floor, metres: measured on the car, then set in the app's settings. */
    val camHeight: Double = 0.12,
)

/** One raw depth image: uint16 millimetres (0 = no depth), optional uint8 confidence, intrinsics at depth resolution. */
class RawDepth(
    val w: Int, val h: Int,
    val depthMm: ShortArray,
    val confidence: ByteArray?,
    val fx: Double, val fy: Double, val cx: Double, val cy: Double,
    val pose: ArPose,
    val stampNs: Long,
)

class Buckets(val ranges: DoubleArray, val fresh: BooleanArray, val counts: IntArray)

/** Raw depth to the policy's 8 ranges. Stateful only in the held values. */
class DepthBucketizer(val p: DepthParams = DepthParams()) {
    private val held = DoubleArray(p.nBuckets) { p.maxRange }
    private val scratch = Array(p.nBuckets) { DoubleArray(0) }
    private val used = IntArray(p.nBuckets)

    fun reset() = held.fill(p.maxRange)

    fun process(d: RawDepth): Buckets {
        val pose = d.pose
        val theta = pose.floorPose(0.0).third
        val x = pose.qx; val y = pose.qy; val z = pose.qz; val w = pose.qw
        // Rotation matrix of the unit quaternion, row-major.
        val r00 = 1 - 2 * (y * y + z * z); val r01 = 2 * (x * y - z * w); val r02 = 2 * (x * z + y * w)
        val r10 = 2 * (x * y + z * w); val r11 = 1 - 2 * (x * x + z * z); val r12 = 2 * (y * z - x * w)
        val r20 = 2 * (x * z - y * w); val r21 = 2 * (y * z + x * w); val r22 = 1 - 2 * (x * x + y * y)
        val floorY = pose.ty - p.camHeight
        val width = p.fovRad / p.nBuckets
        used.fill(0)
        val colX = DoubleArray(d.w) { (it - d.cx) / d.fx }
        for (v in 0 until d.h) {
            val rowY = -(v - d.cy) / d.fy
            for (u in 0 until d.w) {
                val i = v * d.w + u
                val mm = d.depthMm[i].toInt() and 0xFFFF
                if (mm == 0) continue
                if (d.confidence != null && (d.confidence[i].toInt() and 0xFF) < p.confMin) continue
                val zc = mm / 1000.0
                val px = colX[u] * zc; val py = rowY * zc; val pz = -zc
                val wx = r00 * px + r01 * py + r02 * pz
                val wy = r10 * px + r11 * py + r12 * pz
                val wz = r20 * px + r21 * py + r22 * pz
                val dx = wx; val dy = -wz
                val r = hypot(dx, dy)
                val h = wy + pose.ty - floorY
                if (h < p.hMinBase + p.hMinPerM * r || h > p.hMax) continue
                val bearing = wrapAngle(atan2(dy, dx) - theta)
                val k = Math.floor((bearing + p.fovRad / 2) / width).toInt()
                if (k < 0 || k >= p.nBuckets) continue
                if (used[k] == scratch[k].size) scratch[k] = scratch[k].copyOf(max(64, used[k] * 2))
                scratch[k][used[k]++] = r
            }
        }
        val ranges = DoubleArray(p.nBuckets)
        val fresh = BooleanArray(p.nBuckets)
        for (k in 0 until p.nBuckets) {
            if (used[k] >= p.minPixels) {
                val a = scratch[k].copyOf(used[k]).also { it.sort() }
                val q = a[((used[k] - 1) * p.quantile).toInt()]
                held[k] = min(max(q, p.minRange), p.maxRange)
                fresh[k] = true
            }
            ranges[k] = held[k]
        }
        return Buckets(ranges, fresh, used.copyOf())
    }
}
