package dev.dylantamayo.car.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.round

/** What the shield did to a command. */
object Did {
    const val PASSED = 0
    const val CAPPED = 1
    const val BRAKED = 2
    const val UNSTUCK = 3
}

data class Shielded(val steer: Double, val throttle: Double, val did: Int)

/** Port of envs/shield.py. */
object Shield {
    fun allowedSpeed(distance: Double, s: ShieldConfig): Double =
        if (distance <= s.margin) 0.0 else max(s.floor, (distance - s.margin) / s.horizon)

    /** Forward distance (depth, front ultrasonic) and reverse distance (back ultrasonic). */
    fun reportedDistances(depth: DoubleArray, ultra: DoubleArray, names: List<String>): Pair<Double, Double> {
        var forward = depth.min()
        val front = names.indexOf("front")
        if (front >= 0) forward = min(forward, ultra[front])
        val back = names.indexOf("back")
        return forward to (if (back >= 0) ultra[back] else Double.POSITIVE_INFINITY)
    }

    fun throttle(
        throttle: Double, speed: Double, forwardM: Double, backM: Double,
        s: ShieldConfig, maxSpeedFwd: Double, maxSpeedRev: Double,
    ): Pair<Double, Int> {
        val out: Double
        if (throttle > 0.0) {
            val allowed = allowedSpeed(forwardM, s)
            if (speed > allowed + s.slack) return -s.brake to Did.BRAKED
            out = min(throttle, allowed / maxSpeedFwd)
        } else if (throttle < 0.0) {
            val allowed = allowedSpeed(backM, s)
            if (-speed > allowed + s.slack) return s.brake to Did.BRAKED
            out = max(throttle, -allowed / maxSpeedRev)
        } else {
            return throttle to Did.PASSED
        }
        return out to (if (abs(out - throttle) > 1e-6) Did.CAPPED else Did.PASSED)
    }
}

/** The shield plus backing out of a spot its cap holds the car in. State: held, left, steer. */
class Unstick private constructor(private val s: ShieldConfig, private val after: Int, private val length: Int) {
    constructor(s: ShieldConfig, dt: Double) : this(
        s, max(1, round(s.unstickAfter / dt).toInt()), max(1, round(s.unstickFor / dt).toInt()),
    )

    private var held = 0
    private var left = 0
    private var steer = 0.0

    /** An independent copy, so a proposal can be previewed without advancing the real one. */
    fun copy(): Unstick = Unstick(s, after, length).also { it.held = held; it.left = left; it.steer = steer }

    fun step(
        steer: Double, throttle: Double, speed: Double, forwardM: Double, backM: Double,
        maxSpeedFwd: Double, maxSpeedRev: Double,
    ): Shielded {
        if (left > 0) {
            left -= 1
            val (out, _) = Shield.throttle(-s.unstickThrottle, speed, forwardM, backM, s, maxSpeedFwd, maxSpeedRev)
            if (out == 0.0) left = 0
            return Shielded(this.steer, out, Did.UNSTUCK)
        }
        val (out, did) = Shield.throttle(throttle, speed, forwardM, backM, s, maxSpeedFwd, maxSpeedRev)
        if (s.unstickAfter > 0.0) {
            val isHeld = did == Did.CAPPED && throttle > 0.0 && abs(speed) < s.unstickSpeed
            held = if (isHeld) held + 1 else 0
            if (held >= after && Shield.allowedSpeed(backM, s) > 0.0) {
                held = 0
                left = length
                this.steer = -steer
            }
        }
        return Shielded(steer, out, did)
    }
}
