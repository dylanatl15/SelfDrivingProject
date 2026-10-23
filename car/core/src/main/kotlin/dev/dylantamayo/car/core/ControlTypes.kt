package dev.dylantamayo.car.core

/** Things other threads ask of the control thread. Handled at the top of the next step. */
sealed class Request {
    object Stop : Request()
    object WebManual : Request()
    object WebAuto : Request()
    class Drive(val steer: Double, val throttle: Double) : Request()
    class Goal(val x: Double, val y: Double) : Request()
    object ClearGoals : Request()
    class Assist(val on: Boolean) : Request()
    object WebHeartbeat : Request()
}

/** One immutable snapshot for the HUD and the network. */
class ControlState(
    val t: Double, val mode: Mode, val source: Source, val reason: String,
    val tracking: Boolean, val espUp: Boolean, val padConnected: Boolean,
    val steer: Double, val throttle: Double, val did: Int,
    val proposal: Proposal?, val goals: List<DoubleArray>, val assist: Boolean,
    val badCrc: Int, val telemetryAge: Double, val speed: Double, val loopMs: Double,
)
