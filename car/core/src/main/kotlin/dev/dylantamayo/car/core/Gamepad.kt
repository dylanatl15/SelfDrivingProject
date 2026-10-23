package dev.dylantamayo.car.core

import kotlin.math.abs

/** One reading of the DS4 in Android's standard-gamepad terms (docs/phone-app-plan.md 7.8). */
data class PadState(
    val stickX: Double = 0.0, val r2: Double = 0.0, val l2: Double = 0.0,
    val cross: Boolean = false, val circle: Boolean = false, val triangle: Boolean = false,
    val r1: Boolean = false, val l1: Boolean = false, val options: Boolean = false,
)

enum class PadEvent { MANUAL, STOP, AUTO, DROP_GOAL, CLEAR_GOALS, TOGGLE_ASSIST }

/** Deadzones, mapping and button edges. Pure, so the mapping is tested without a controller. */
class GamepadMapper(private val stickDead: Double = 0.08, private val triggerDead: Double = 0.05) {
    private var prev = PadState()

    private fun dead(v: Double, d: Double) = if (abs(v) < d) 0.0 else v

    /** Steering: positive is left, so stick right (+x) gives a negative value. */
    fun steer(s: PadState) = -dead(s.stickX, stickDead)
    /** Throttle R2 - L2, in [-1, 1] before the max-manual scaling. */
    fun throttle(s: PadState) = dead(s.r2, triggerDead) - dead(s.l2, triggerDead)
    fun triggersReleased(s: PadState) = dead(s.r2, triggerDead) == 0.0 && dead(s.l2, triggerDead) == 0.0
    /** The human grabbing the controls during AUTO. */
    fun takeover(s: PadState) = abs(s.stickX) > 0.3 || s.r2 > 0.3 || s.l2 > 0.3

    /** Rising edges since the last call. */
    fun events(s: PadState): List<PadEvent> {
        val out = ArrayList<PadEvent>()
        if (s.cross && !prev.cross) out.add(PadEvent.MANUAL)
        if (s.circle && !prev.circle) out.add(PadEvent.STOP)
        if (s.triangle && !prev.triangle) out.add(PadEvent.AUTO)
        if (s.r1 && !prev.r1) out.add(PadEvent.DROP_GOAL)
        if (s.l1 && !prev.l1) out.add(PadEvent.CLEAR_GOALS)
        if (s.options && !prev.options) out.add(PadEvent.TOGGLE_ASSIST)
        prev = s
        return out
    }
}
