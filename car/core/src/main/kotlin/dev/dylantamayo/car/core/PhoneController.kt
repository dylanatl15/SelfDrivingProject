package dev.dylantamayo.car.core

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.PI

/** An ARCore camera pose: metres and a unit quaternion in ARCore's +Y-up world frame. */
data class ArPose(
    val tx: Double, val ty: Double, val tz: Double,
    val qx: Double, val qy: Double, val qz: Double, val qw: Double,
    val tracking: Boolean = true,
) {
    /** The car's pose on the floor (x = X, y = -Z, heading left-positive), `mountForward` behind the lens. */
    fun floorPose(mountForward: Double): Triple<Double, Double, Double> {
        val fx = -2.0 * (qx * qz + qw * qy)
        val fz = -(1.0 - 2.0 * (qx * qx + qy * qy))
        val theta = atan2(-fz, fx)
        return Triple(tx - mountForward * cos(theta), -tz - mountForward * sin(theta), theta)
    }
}

/** One depth image already cut into buckets (bucket 0 rightmost). */
class DepthImage(
    val ranges: DoubleArray, val fresh: BooleanArray, val fov: Double, val stamp: Double, val pose: ArPose,
)

fun wrapAngle(a: Double): Double {
    val tau = 2.0 * PI
    var r = (a + PI) % tau
    if (r < 0.0) r += tau
    return r - PI
}

/** Seconds since the range to the goal last fell to a new low (envs/goals.py). */
class GoalPatience(private val gain: Double) {
    private var best = Double.POSITIVE_INFINITY
    var seconds = 0.0
        private set

    fun reset(range: Double) { best = range; seconds = 0.0 }

    fun update(range: Double, dt: Double): Double {
        if (range <= best - gain) { best = range; seconds = 0.0 } else seconds += dt
        return seconds
    }
}

/** What the policy wants, and what the shield would make of it, before anything is sent. */
data class Proposal(val steer: Double, val throttle: Double, val shielded: Shielded)

/**
 * The phone's half of the control loop (port of link/phone.py). Call [observe] every control step,
 * then send exactly one command built by [actAuto], [commit] or [manual].
 */
class PhoneController(val bundle: ModelBundle, private val policy: Policy?) {
    private val o = bundle.obs
    private val depthCfg = bundle.depth
    private val names = bundle.ultrasonic.names
    private val builder = ObservationBuilder(o)
    private val dirs = bundle.ultrasonic.anglesRad.map { doubleArrayOf(cos(it), sin(it)) }
    private val memory = if (o.memorySectors > 0) {
        EgoMemory(o.memorySectors, o.memorySeconds, o.normMemoryMax, depthCfg.nBuckets + names.size)
    } else null
    private val patience = if (o.goalPatience) GoalPatience(o.patienceGain) else null

    /** The steering limit a full-lock command maps onto; measure the car, then set this. */
    var maxSteerDeg = Math.toDegrees(bundle.car.maxSteerRad)
    var speedWindow = 0.2
    var seq = 0
        private set
    var didLast = Did.PASSED
        private set
    private var sentSteer = 0.0
    private var sentThrottle = 0.0
    /** The fractions of full lock and throttle the last `$C` carried. */
    val lastSteer get() = sentSteer
    val lastThrottle get() = sentThrottle

    private var unstick = Unstick(bundle.shield, bundle.dt)
    private var tracked = Triple(0.0, 0.0, 0.0)
    private var prevRaw: DoubleArray? = null
    private class Sample(val t: Double, val x: Double, val y: Double)
    private val poses = ArrayDeque<Sample>()
    private var vEstimate = 0.0
    private var pin: Pair<Double, Double>? = null
    private var depth = DoubleArray(0)
    private var ultra = DoubleArray(0)
    private var speed = 0.0

    fun observe(
        t: Telemetry, image: DepthImage, pose: ArPose, pinWorld: DoubleArray?,
        now: Double, dt: Double, start: Boolean = false,
    ): FloatArray {
        val (x, y, theta) = pose.floorPose(depthCfg.mountForward)
        if (start) begin(dt, Triple(x, y, theta))
        if (pose.tracking) tracked = Triple(x, y, theta)

        val raw = DoubleArray(names.size) { t.ultrasonic(names[it]) }
        ultra = DoubleArray(raw.size) { if (raw[it] < 0.0) bundle.ultrasonic.maxRange else raw[it] }
        speed = speedOf(t, x, y, theta, now, pose.tracking)
        depth = image.ranges.copyOf()

        val slots = DoubleArray(o.nUltrasonic) { if (it < ultra.size) ultra[it] else bundle.ultrasonic.maxRange }
        val frame = builder.frame(
            depth, min(abs(speed) / depthCfg.speedRef, 1.0), slots, speed,
            Math.toRadians(t.steerDeg), sentThrottle, sentSteer,
        )
        val ring = memory?.let { remember(image, raw, x, y, theta, now, pose.tracking) }
        val goal = if (o.goalBlock) goal(pinWorld, dt, start) else null
        return if (start) builder.reset(frame, ring, goal) else builder.push(frame, ring, goal)
    }

    private fun begin(dt: Double, pose: Triple<Double, Double, Double>) {
        memory?.reset(dt)
        unstick = Unstick(bundle.shield, dt)
        sentSteer = 0.0; sentThrottle = 0.0
        didLast = Did.PASSED
        tracked = pose
        prevRaw = null
        poses.clear()
        vEstimate = 0.0
        pin = null
    }

    private fun speedOf(t: Telemetry, x: Double, y: Double, theta: Double, now: Double, tracking: Boolean): Double {
        if (t.flags and Protocol.FLAG_NO_ENCODER == 0) return t.speedMps
        if (!tracking) { poses.clear(); return vEstimate }
        poses.addLast(Sample(now, x, y))
        while (poses.size > 1 && now - poses[1].t >= speedWindow) poses.removeFirst()
        val first = poses.first()
        if (now > first.t) vEstimate = ((x - first.x) * cos(theta) + (y - first.y) * sin(theta)) / (now - first.t)
        return vEstimate
    }

    private fun remember(image: DepthImage, raw: DoubleArray, x: Double, y: Double, theta: Double, now: Double, tracking: Boolean): FloatArray {
        val m = memory!!
        val prev = prevRaw
        val changed = BooleanArray(raw.size) { prev == null || raw[it] != prev[it] }
        prevRaw = raw.copyOf()
        if (!tracking) {
            m.clear()
            m.insert(DoubleArray(0), DoubleArray(0), DoubleArray(0))
            return m.ring(x, y, theta, now)
        }
        val n = image.ranges.size
        val px = ArrayList<Double>(); val py = ArrayList<Double>(); val ps = ArrayList<Double>()
        val (cx, cy, ct) = image.pose.floorPose(depthCfg.mountForward)
        for (i in 0 until n) {
            val d = image.ranges[i]
            if (!(image.fresh[i] && d < o.normDepthMax)) continue
            val a = -image.fov / 2.0 + image.fov / n * (i + 0.5)
            val fwd = depthCfg.mountForward + d * cos(a)
            val left = d * sin(a)
            px.add(cx + cos(ct) * fwd - sin(ct) * left)
            py.add(cy + sin(ct) * fwd + cos(ct) * left)
            ps.add(image.stamp)
        }
        for (i in raw.indices) {
            if (!(changed[i] && raw[i] >= 0.0 && raw[i] < o.normUltraMax)) continue
            val fwd = bundle.ultrasonic.mounts[i][0] + raw[i] * dirs[i][0]
            val left = bundle.ultrasonic.mounts[i][1] + raw[i] * dirs[i][1]
            px.add(x + cos(theta) * fwd - sin(theta) * left)
            py.add(y + sin(theta) * fwd + cos(theta) * left)
            ps.add(now)
        }
        m.insert(px.toDoubleArray(), py.toDoubleArray(), ps.toDoubleArray())
        return m.ring(x, y, theta, now)
    }

    private fun goal(pinWorld: DoubleArray?, dt: Double, start: Boolean): FloatArray {
        val (x, y, theta) = tracked
        val floor = pinWorld?.let { it[0] to -it[2] }
        val new = start || floor != pin
        pin = floor
        val r: Double
        val b: Double
        if (floor == null) {
            r = Double.POSITIVE_INFINITY; b = 0.0
        } else {
            val dx = floor.first - x
            val dy = floor.second - y
            r = hypot(dx, dy)
            b = wrapAngle(atan2(dy, dx) - theta)
        }
        var waited: Double? = null
        patience?.let {
            if (new) it.reset(r) else it.update(r, dt)
            waited = it.seconds
        }
        return builder.goal(r, b, waited)
    }

    /** The policy's command and the shield's verdict on it. Pure: no state advances. */
    fun proposal(obs: FloatArray): Proposal {
        val p = checkNotNull(policy) { "no policy loaded" }
        val action = p.run(obs)
        val steer = action[0].coerceIn(-1f, 1f).toDouble()
        val throttle = action[1].coerceIn(-1f, 1f).toDouble()
        return Proposal(steer, throttle, shield(unstick.copy(), steer, throttle))
    }

    private fun shield(u: Unstick, steer: Double, throttle: Double): Shielded {
        if (!bundle.shield.enabled) return Shielded(steer, throttle, Did.PASSED)
        val (fwd, back) = Shield.reportedDistances(depth, ultra, names)
        return u.step(steer, throttle, speed, fwd, back, bundle.car.maxSpeedFwd, bundle.car.maxSpeedRev)
    }

    /** Run the policy, shield it, and return the `$C` frame. */
    fun actAuto(obs: FloatArray): String {
        val p = checkNotNull(policy) { "no policy loaded" }
        val action = p.run(obs)
        val s = shield(unstick, action[0].coerceIn(-1f, 1f).toDouble(), action[1].coerceIn(-1f, 1f).toDouble())
        return commit(s.steer, s.throttle, s.did)
    }

    /** A person's command, optionally through the shield (assist). */
    fun manual(steer: Double, throttle: Double, assist: Boolean): String {
        val s = if (assist) shield(unstick, steer, throttle) else Shielded(steer, throttle, Did.PASSED)
        return commit(s.steer, s.throttle, s.did)
    }

    /** Send these fractions of full lock and full throttle; they become the next input's last commands. */
    fun commit(steer: Double, throttle: Double, did: Int = Did.PASSED): String {
        didLast = did
        sentSteer = steer
        sentThrottle = throttle
        val frame = Protocol.encodeCommand(Command(seq, steer * maxSteerDeg, throttle))
        seq = (seq + 1) and 0xFFFF
        return frame
    }
}
