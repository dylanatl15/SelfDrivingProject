package dev.dylantamayo.car.core

import java.util.Queue

/** What the bridge needs to know about the world, kept behind an interface so it tests without a phone. */
interface BridgeScene {
    fun now(): Double
    /** Floor [x, y] under the video pixel (u, v) as of capture time [frameT] (µs), or null. */
    fun tapToFloor(u: Double, v: Double, frameT: Long): DoubleArray?
    /** Floor [x, y] for a point [dx] ahead and [dy] left of the car, or null when the pose is unknown. */
    fun carToFloor(dx: Double, dy: Double): DoubleArray?
    /** Video position (u, v in 0..1) of a floor point, or null when it is not in view. */
    fun floorToImage(x: Double, y: Double): DoubleArray?
}

/** Live numbers the control loop does not own. */
data class Extras(
    val us: DoubleArray = doubleArrayOf(-1.0, -1.0, -1.0, -1.0),
    val depth: DoubleArray = DoubleArray(0), val depthFresh: BooleanArray = BooleanArray(0),
    val goalRange: Double? = null, val goalBearing: Double? = null, val patience: Double = 0.0,
    val battery: Double? = null, val thermal: String = "none",
    val inferMs: Double = 0.0, val flags: List<String> = emptyList(),
    val pose: Triple<Double, Double, Double>? = null,
    val trail: List<DoubleArray> = emptyList(), val points: List<DoubleArray> = emptyList(),
)

/**
 * The phone's end of carlink v1 (docs/carlink.md): turns viewer messages into control [Request]s,
 * owns the web driving lease, and renders [ControlState] as outgoing messages. Pure and single-threaded
 * per call site; the owner serialises calls.
 */
class CarBridge(
    private val requests: Queue<Request>,
    private val scene: BridgeScene,
    private val lease: Lease = Lease(),
    private val camera: String = "rear",
    private val model: String = "",
) {
    var videoWanted = Pair(false, false)
        private set
    var keyframeRequested = false
    /** Bcrypt hashes the hub pushed for offline login. */
    var users: Map<String, String> = emptyMap()
        private set
    var publicVideo = false
        private set
    private var lastMode = Mode.STOPPED
    private var nextGoalId = 1
    private val goalIds = ArrayList<Int>()

    val driver: String? get() = lease.holder

    fun hello(): String = Carlink.message("hello", "car" to "selfdrive", "app" to 1, "model" to model, "camera" to camera)

    /** Handles one hub -> phone frame; returns frames to send back to the hub. */
    fun onMessage(text: String): List<String> {
        val m = Carlink.tag(text, null)?.let { reparse(text) } ?: return emptyList()
        val type = m["type"] as String
        val user = m["user"] as? String
        val now = scene.now()
        when (type) {
            "video_want" -> { videoWanted = Pair(m["h264"] == true, m["jpeg"] == true); return emptyList() }
            "keyframe" -> { keyframeRequested = true; return emptyList() }
            "users" -> {
                @Suppress("UNCHECKED_CAST")
                users = (m["users"] as? Map<String, Any?>)?.mapNotNull { (k, v) -> (v as? String)?.let { k to it } }?.toMap() ?: users
                return emptyList()
            }
            "viewer_left" -> { if (user != null) lease.release(user); return emptyList() }
        }
        if (user == null && type != "video" && type != "ping") return emptyList()
        // The hub vets too, but the phone is the authority.
        Carlink.vet(type, user, user != null && user == lease.holder)?.let { why ->
            return if (type == "lease") emptyList() else listOf(refused(type, why))
        }
        when (type) {
            "stop" -> { requests.add(Request.Stop); lease.expire(now); return listOf(event("estop", "by" to user)) }
            "lease" -> {
                val take = m["take"] == true
                if (take) {
                    if (!lease.take(user!!, now)) return listOf(refused("lease", "held by ${lease.holder}"))
                } else lease.release(user!!)
                return listOf(Carlink.message("lease", "holder" to lease.holder))
            }
            "mode" -> {
                lease.touch(user!!, now)
                when ((m["want"] as? String)?.lowercase()) {
                    "manual" -> requests.add(Request.WebManual)
                    "auto" -> requests.add(Request.WebAuto)
                    "stopped" -> requests.add(Request.Stop)
                    else -> return listOf(refused("mode", "unknown mode"))
                }
            }
            "drive" -> {
                lease.touch(user!!, now)
                val s = (m["steer"] as? Double) ?: return emptyList()
                val t = (m["throttle"] as? Double) ?: return emptyList()
                requests.add(Request.Drive(s, t))
                requests.add(Request.WebHeartbeat)
            }
            "heartbeat" -> { lease.touch(user!!, now); requests.add(Request.WebHeartbeat) }
            "goals_clear" -> { requests.add(Request.ClearGoals); goalIds.clear() }
            "assist" -> requests.add(Request.Assist(m["shield"] == true))
            "public" -> publicVideo = m["viewing"] == true
            "goal" -> return goal(m)
            "ping", "video" -> {}
        }
        return emptyList()
    }

    private fun reparse(text: String): Map<String, Any?> {
        @Suppress("UNCHECKED_CAST")
        return Json.parse(text) as Map<String, Any?>
    }

    private fun goal(m: Map<String, Any?>): List<String> {
        val tap = m["tap"] as? Map<*, *>
        val floor = m["floor"] as? Map<*, *>
        val at = when {
            tap != null -> {
                val u = tap["u"] as? Double; val v = tap["v"] as? Double
                if (u == null || v == null || u !in 0.0..1.0 || v !in 0.0..1.0) return listOf(refused("goal", "bad tap"))
                scene.tapToFloor(u, v, ((tap["frame_t"] as? Double) ?: 0.0).toLong())
                    ?: return listOf(refused("goal", "that point is not on the floor"))
            }
            floor != null -> {
                val dx = floor["dx"] as? Double; val dy = floor["dy"] as? Double
                if (dx == null || dy == null) return listOf(refused("goal", "bad floor goal"))
                scene.carToFloor(dx, dy) ?: return listOf(refused("goal", "no pose"))
            }
            else -> return listOf(refused("goal", "no target"))
        }
        requests.add(Request.Goal(at[0], at[1]))
        goalIds.add(nextGoalId++)
        return emptyList()
    }

    /** The 10 Hz `state` frame. Mode changes also yield an event. */
    fun state(cs: ControlState, x: Extras = Extras(), nowMs: Long = System.currentTimeMillis()): List<String> {
        lease.expire(scene.now())
        while (goalIds.size > cs.goals.size) goalIds.removeAt(0)
        val goals = cs.goals.mapIndexed { i, g ->
            val fx = g[0]; val fy = -g[2]
            val uv = scene.floorToImage(fx, fy)
            linkedMapOf("id" to goalIds.getOrElse(i) { i + 1 }, "x" to fx, "y" to fy, "u" to uv?.get(0), "v" to uv?.get(1))
        }
        val out = ArrayList<String>()
        out.add(Carlink.message(
            "state",
            "t" to nowMs, "mode" to cs.mode.name, "source" to cs.source.name.lowercase(), "driver" to driver,
            "tracking" to cs.tracking, "v" to cs.speed,
            "sent" to mapOf("steer" to cs.steer, "throttle" to cs.throttle),
            "proposal" to cs.proposal?.let { mapOf("steer" to it.steer, "throttle" to it.throttle) },
            "shield" to shieldName(cs.did), "assist" to cs.assist,
            "us" to x.us, "depth" to x.depth, "depth_fresh" to x.depthFresh.map { if (it) 1 else 0 },
            "goal" to x.goalRange?.let { mapOf("range" to it, "bearing" to x.goalBearing) },
            "patience" to x.patience, "goals" to goals,
            "esp32" to mapOf("age_ms" to cs.telemetryAge * 1000.0, "flags" to x.flags, "up" to cs.espUp, "bad_crc" to cs.badCrc),
            "loop" to mapOf("period_ms" to cs.loopMs, "infer_ms" to x.inferMs),
            "pad" to cs.padConnected, "thermal" to x.thermal, "battery" to x.battery, "reason" to cs.reason,
        ))
        if (cs.mode != lastMode) {
            out.add(event("mode", "from" to lastMode.name, "to" to cs.mode.name, "why" to cs.reason))
            if (lastMode == Mode.AUTO && cs.mode == Mode.STOPPED && cs.goals.isEmpty()) out.add(event("arrived"))
            lastMode = cs.mode
        }
        return out
    }

    /** The 2 Hz `map` frame. */
    fun map(cs: ControlState, x: Extras): String = Carlink.message(
        "map",
        "pose" to x.pose?.let { mapOf("x" to it.first, "y" to it.second, "theta" to it.third) },
        "trail" to x.trail, "points" to x.points,
        "goals" to cs.goals.mapIndexed { i, g -> mapOf("id" to goalIds.getOrElse(i) { i + 1 }, "x" to g[0], "y" to -g[2]) },
    )

    private fun shieldName(did: Int) = when (did) {
        Did.CAPPED -> "capped"; Did.BRAKED -> "braked"; Did.UNSTUCK -> "backing"; else -> "passed"
    }

    private fun event(kind: String, vararg f: Pair<String, Any?>) = Carlink.message("event", "kind" to kind, *f)
    private fun refused(what: String, why: String) = event("refused", "what" to what, "why" to why)
}
