package dev.dylantamayo.car.core

enum class Mode { STOPPED, MANUAL, AUTO }

/** Who is steering in MANUAL. */
enum class Source { NONE, GAMEPAD, WEB }

/** What the control loop knows each step; the arbiter's watchdog rows read it. */
data class Conditions(
    val tracking: Boolean,
    val goalQueued: Boolean,
    val espUp: Boolean,
    val gamepadConnected: Boolean,
    /** Seconds since the web driver's last heartbeat, or null with no web driver. */
    val webHeartbeatAge: Double?,
    val thermalCritical: Boolean = false,
    /** A depth snapshot newer than the loop's staleness limit exists. */
    val depthOk: Boolean = true,
)

/**
 * The mode state machine of docs/phone-app-plan.md 7.7. Pure: time arrives as an argument,
 * so every row of the table is a unit test with no clock.
 */
class ModeArbiter {
    var mode = Mode.STOPPED; private set
    var source = Source.NONE; private set
    /** Why the last request was refused, or why the mode last fell to STOPPED. */
    var reason = ""; private set

    private var trackingLostAt: Double? = null
    private var depthLostAt: Double? = null
    private var lastDrive = Double.NEGATIVE_INFINITY
    private var last: Conditions? = null

    private fun stop(why: String) { mode = Mode.STOPPED; source = Source.NONE; reason = why }

    fun estop() = stop("e-stop")

    /** DS4 Cross. Needs the triggers released so the car does not leap on the press. */
    fun gamepadManual(triggersReleased: Boolean): Boolean {
        if (mode != Mode.STOPPED) return false
        if (!triggersReleased) { reason = "release the triggers"; return false }
        mode = Mode.MANUAL; source = Source.GAMEPAD; reason = ""
        return true
    }

    /** Web "Manual" from the driver. Ignored while the gamepad is the source. */
    fun webManual(now: Double): Boolean {
        if (mode != Mode.STOPPED) return false
        mode = Mode.MANUAL; source = Source.WEB; lastDrive = now; reason = ""
        return true
    }

    /** DS4 Triangle or web "Auto" from the driver. Returns null when accepted, else the refusal reason. */
    fun requestAuto(fromGamepad: Boolean): String? {
        if (!fromGamepad && source == Source.GAMEPAD) return "gamepad has control"
        val c = last ?: return "no state yet".also { reason = it }
        val why = when {
            !c.tracking -> "not tracking"
            !c.depthOk -> "no depth"
            !c.goalQueued -> "no goal queued"
            !c.espUp -> "ESP32 link down"
            !supervised(c) -> "nobody supervising"
            else -> null
        }
        if (why != null) { reason = why; return why }
        mode = Mode.AUTO; source = if (fromGamepad) Source.GAMEPAD else Source.WEB; reason = ""
        return null
    }

    /** The DS4 stick or a trigger moved past 0.3 while in AUTO: the human takes over. */
    fun gamepadTakeover() {
        if (mode == Mode.AUTO) { mode = Mode.MANUAL; source = Source.GAMEPAD; reason = "gamepad takeover" }
    }

    /** A web `drive` message arrived. */
    fun webDrive(now: Double) { if (source == Source.WEB) lastDrive = now }

    /** AUTO ran out of goals. */
    fun arrived() { if (mode == Mode.AUTO) stop("arrived") }

    /** Web manual throttle is zero once drive messages stop for 250 ms. */
    fun webThrottleLive(now: Double): Boolean = source != Source.WEB || now - lastDrive <= 0.25

    private fun supervised(c: Conditions) = c.gamepadConnected || (c.webHeartbeatAge != null && c.webHeartbeatAge <= 1.0)

    /** The watchdog rows. Call once per control step. */
    fun update(now: Double, c: Conditions): Mode {
        last = c
        if (c.tracking) trackingLostAt = null else if (trackingLostAt == null) trackingLostAt = now
        if (c.depthOk) depthLostAt = null else if (depthLostAt == null) depthLostAt = now
        when {
            c.thermalCritical && mode != Mode.STOPPED -> stop("thermal")
            !c.espUp && mode != Mode.STOPPED -> stop("ESP32 link lost")
            mode == Mode.AUTO && trackingLostAt?.let { now - it > 1.0 } == true -> stop("tracking lost")
            mode == Mode.AUTO && depthLostAt?.let { now - it > 1.0 } == true -> stop("depth lost")
            mode == Mode.AUTO && !supervised(c) -> stop("supervision lost")
            mode == Mode.MANUAL && source == Source.GAMEPAD && !c.gamepadConnected -> stop("gamepad disconnected")
            mode == Mode.MANUAL && source == Source.WEB && now - lastDrive > 2.0 -> stop("web drive timeout")
        }
        return mode
    }
}
