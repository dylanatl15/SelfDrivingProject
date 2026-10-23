package dev.dylantamayo.car.core

import kotlin.math.cos
import kotlin.math.sin

/** Port of envs/obs.py `ObservationBuilder`: blocks are computed in Double and stored as Float. */
class ObservationBuilder(private val c: ObsConfig) {
    private val stack = ArrayDeque<FloatArray>()
    private var ring: FloatArray? = null
    private var goal: FloatArray? = null

    private fun unitToPm1(v: Double, scale: Double) = (v / scale).coerceIn(0.0, 1.0) * 2.0 - 1.0

    fun frame(
        depth: DoubleArray, depthConfidence: Double, ultrasonic: DoubleArray,
        speed: Double, steer: Double, lastThrottle: Double, lastSteer: Double,
    ): FloatArray {
        val out = FloatArray(c.perFrame)
        var i = 0
        for (k in 0 until c.nDepth) out[i++] = unitToPm1(depth[k], c.normDepthMax).toFloat()
        out[i++] = (depthConfidence.coerceIn(0.0, 1.0) * 2.0 - 1.0).toFloat()
        for (k in 0 until c.nUltrasonic) out[i++] = unitToPm1(ultrasonic[k], c.normUltraMax).toFloat()
        out[i++] = (speed / c.normSpeedMax).coerceIn(-1.0, 1.0).toFloat()
        out[i++] = (steer / c.normSteerMax).coerceIn(-1.0, 1.0).toFloat()
        out[i++] = lastThrottle.coerceIn(-1.0, 1.0).toFloat()
        out[i] = lastSteer.coerceIn(-1.0, 1.0).toFloat()
        return out
    }

    /** `waitedS` is the goal clock, needed with goal patience. An infinite range reads as +1, dead ahead. */
    fun goal(rangeM: Double, bearing: Double, waitedS: Double?): FloatArray {
        val out = ArrayList<Float>(4)
        out.add(unitToPm1(rangeM, c.normGoalMax).toFloat())
        out.add(sin(bearing).toFloat())
        out.add(cos(bearing).toFloat())
        if (c.goalPatience) {
            requireNotNull(waitedS) { "goal_patience needs the seconds waited" }
            out.add(unitToPm1(waitedS, c.normPatienceMax).toFloat())
        }
        return out.toFloatArray()
    }

    fun reset(first: FloatArray, ring: FloatArray?, goal: FloatArray?): FloatArray {
        stack.clear()
        repeat(c.frameStack) { stack.addLast(first.copyOf()) }
        set(ring, goal)
        return stacked()
    }

    fun push(frame: FloatArray, ring: FloatArray?, goal: FloatArray?): FloatArray {
        stack.addLast(frame.copyOf())
        while (stack.size > c.frameStack) stack.removeFirst()
        set(ring, goal)
        return stacked()
    }

    private fun set(ring: FloatArray?, goal: FloatArray?) {
        require((ring?.size ?: 0) == 2 * c.memorySectors) { "memory ring must have ${2 * c.memorySectors} floats" }
        require((goal?.size ?: 0) == c.goalSize) { "goal block must have ${c.goalSize} floats" }
        this.ring = ring
        this.goal = goal
    }

    /** Oldest frame first, then the memory ring and the goal block. */
    fun stacked(): FloatArray {
        val out = FloatArray(c.size)
        var i = 0
        for (f in stack) { f.copyInto(out, i); i += f.size }
        ring?.let { it.copyInto(out, i); i += it.size }
        goal?.let { it.copyInto(out, i) }
        return out
    }
}
