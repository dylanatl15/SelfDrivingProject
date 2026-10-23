package dev.dylantamayo.car.app

import android.os.Process
import android.os.SystemClock
import android.util.Log
import dev.dylantamayo.car.core.ArPose
import dev.dylantamayo.car.core.ControlState
import dev.dylantamayo.car.core.Request
import dev.dylantamayo.car.core.Conditions
import dev.dylantamayo.car.core.DepthImage
import dev.dylantamayo.car.core.GamepadMapper
import dev.dylantamayo.car.core.LinkStats
import dev.dylantamayo.car.core.Mode
import dev.dylantamayo.car.core.ModeArbiter
import dev.dylantamayo.car.core.ModelBundle
import dev.dylantamayo.car.core.PadEvent
import dev.dylantamayo.car.core.PadState
import dev.dylantamayo.car.core.PhoneController
import dev.dylantamayo.car.core.Policy
import dev.dylantamayo.car.core.Proposal
import dev.dylantamayo.car.core.Source
import dev.dylantamayo.car.core.Telemetry
import dev.dylantamayo.car.core.CarTransport
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * The 30 Hz control thread: the only writer of `$C` (docs/phone-app-plan.md 7.1, 7.6).
 * It never blocks on anything but its own sleep.
 */
class ControlLoop(
    private val bundle: ModelBundle,
    policy: Policy?,
    private val runner: ArRunner,
    private val transport: CarTransport,
    private val maxManualThrottle: Double = 0.6,
    private val log: StepLog? = null,
) : Thread("control") {
    private var lastAction = floatArrayOf(0f, 0f)
    private var stepStart = false
    private var stepPin: List<Double>? = null
    private var inferMs = 0.0
    private val controller = PhoneController(bundle, policy?.let { p ->
        Policy { o ->
            val t = nowS()
            p.run(o).also { lastAction = it.copyOf(); inferMs = (nowS() - t) * 1000 }
        }
    })
    private val arbiter = ModeArbiter()
    private val mapper = GamepadMapper()
    val link = LinkStats()
    val requests = ConcurrentLinkedQueue<Request>()
    @Volatile var pad = PadState()
    @Volatile var padConnected = false
    @Volatile var running = true
    val state = AtomicReference<ControlState?>(null)

    private val goals = ArrayList<DoubleArray>()  // ARCore world [x, 0, z]
    private var assist = true
    private var started = false
    private var lastTrackedAt = Double.NEGATIVE_INFINITY
    private var lastWebBeat = Double.NEGATIVE_INFINITY
    private var webSteer = 0.0
    private var webThrottle = 0.0
    private var lastObs: FloatArray? = null

    private fun nowS() = SystemClock.elapsedRealtimeNanos() / 1e9

    init {
        transport.setListener { line -> link.accept(line, nowS()) }
    }

    override fun run() {
        Process.setThreadPriority(Process.THREAD_PRIORITY_DISPLAY)
        val dt = bundle.dt
        var next = nowS()
        while (running) {
            val t0 = nowS()
            try { step(t0, dt) } catch (e: Exception) { Log.e(TAG, "step failed", e); sendBrake() }
            next += dt
            val wait = next - nowS()
            if (wait > 0) sleep((wait * 1000).toLong(), ((wait * 1e6) % 1e6).toInt())
            else if (wait < -0.2) next = nowS()  // far behind: do not try to catch up
        }
    }

    private fun sendBrake() {
        val v = link.last?.speedMps ?: 0.0
        val thr = if (abs(v) > 0.1) -BRAKE * Math.signum(v) else 0.0
        transport.write(controller.commit(0.0, thr))
    }

    private fun floorPos(pose: ArPose) = pose.floorPose(bundle.depth.mountForward)

    private fun handle(r: Request, now: Double) {
        when (r) {
            Request.Stop -> arbiter.estop()
            Request.WebManual -> arbiter.webManual(now)
            Request.WebAuto -> arbiter.requestAuto(false)
            is Request.Drive -> { arbiter.webDrive(now); webSteer = r.steer.coerceIn(-1.0, 1.0); webThrottle = r.throttle.coerceIn(-1.0, 1.0) }
            is Request.Goal -> goals.add(doubleArrayOf(r.x, 0.0, -r.y))
            Request.ClearGoals -> goals.clear()
            is Request.Assist -> assist = r.on
            Request.WebHeartbeat -> lastWebBeat = now
        }
    }

    private fun step(now: Double, dt: Double) {
        val loopStart = now
        val p = runner.latestPose
        val snap = runner.snapshot.get()
        val tel = link.last
        val tracking = p?.tracking == true
        if (tracking) lastTrackedAt = now
        val espUp = transport.connected && !link.silent(now) && tel != null

        // 1. Gamepad events and requests, in arrival order.
        val s = pad
        val padOk = padConnected
        var wantAuto = false
        if (padOk) {
            for (e in mapper.events(s)) when (e) {
                PadEvent.MANUAL -> arbiter.gamepadManual(mapper.triggersReleased(s))
                PadEvent.STOP -> arbiter.estop()
                PadEvent.AUTO -> wantAuto = true
                PadEvent.DROP_GOAL -> if (p != null) {
                    val (x, y, th) = floorPos(p)
                    goals.add(doubleArrayOf(x + 4 * cos(th), 0.0, -(y + 4 * sin(th))))
                }
                PadEvent.CLEAR_GOALS -> goals.clear()
                PadEvent.TOGGLE_ASSIST -> assist = !assist
            }
            if (mapper.takeover(s)) arbiter.gamepadTakeover()
        }
        while (true) handle(requests.poll() ?: break, now)

        val hb = if (lastWebBeat > Double.NEGATIVE_INFINITY) now - lastWebBeat else null
        val depthOk = snap != null && now - snap.stampNs / 1e9 < DEPTH_STALE
        val cond = Conditions(tracking, goals.isNotEmpty(), espUp, padOk, hb, depthOk = depthOk)
        arbiter.update(now, cond)
        if (wantAuto) arbiter.requestAuto(true)

        // 2. Observation (needs a pose, a depth snapshot and telemetry).
        var obs: FloatArray? = null
        if (p != null && snap != null && tel != null && tracking) {
            val gap = now - lastTrackedAt
            val start = !started || gap > 5.0
            val b = snap.buckets
            val image = DepthImage(b.ranges, b.fresh, bundle.depth.fovRad, snap.stampNs / 1e9, snap.pose)
            val pin = goals.firstOrNull()
            stepStart = start; stepPin = pin?.toList()
            obs = controller.observe(tel, image, p, pin, now, dt, start)
            started = true
        } else if (!tracking) {
            // a gap longer than 5 s restarts the episode (handled via lastTrackedAt on resume)
        }
        lastObs = obs

        var proposal: Proposal? = null
        if (obs != null && arbiter.mode != Mode.AUTO) {
            try { proposal = controller.proposal(obs!!) } catch (e: IllegalStateException) {}
        }

        // 3. Arrival.
        if (arbiter.mode == Mode.AUTO && p != null && goals.isNotEmpty()) {
            val (x, y, _) = floorPos(p)
            val g = goals[0]
            if (hypot(g[0] - x, -g[2] - y) <= bundle.goalRadius) {
                goals.removeAt(0)
                if (goals.isEmpty()) arbiter.arrived()
            }
        }

        // 4. The command.
        val mode = arbiter.mode
        val frame: String
        var steer = 0.0; var thr = 0.0
        when {
            mode == Mode.AUTO && obs != null -> {
                frame = controller.actAuto(obs)
                steer = controller.lastSteer; thr = controller.lastThrottle
            }
            mode == Mode.MANUAL -> {
                val src = arbiter.source
                val st: Double; val th: Double
                if (src == Source.GAMEPAD) { st = mapper.steer(s); th = mapper.throttle(s) * maxManualThrottle }
                else { st = webSteer; th = if (arbiter.webThrottleLive(now)) webThrottle * maxManualThrottle else 0.0 }
                // Without an observation (no tracking or depth) the shield has nothing fresh to read: drive unassisted.
                frame = controller.manual(st, th, assist && obs != null)
                steer = controller.lastSteer; thr = controller.lastThrottle
            }
            else -> {
                val v = tel?.speedMps ?: 0.0
                val br = if (abs(v) > 0.1) -BRAKE * Math.signum(v) else 0.0
                frame = controller.commit(0.0, br)
                steer = 0.0; thr = br
            }
        }
        transport.write(frame)
        if (log != null && obs != null && p != null && snap != null && tel != null) {
            log.add(logRow(now, dt, tel, snap, p, obs, mode, frame, loopStart))
        }

        val age = if (link.lastTelemetryAt > Double.NEGATIVE_INFINITY) now - link.lastTelemetryAt else -1.0
        state.set(ControlState(
            now, arbiter.mode, arbiter.source, arbiter.reason, tracking, espUp, padOk,
            steer, thr, controller.didLast, proposal, goals.toList(), assist,
            link.badCrc, age, tel?.speedMps ?: 0.0, (nowS() - loopStart) * 1000,
        ))
    }

    private fun pose(p: ArPose) = listOf(p.tx, p.ty, p.tz, p.qx, p.qy, p.qz, p.qw, p.tracking)

    private fun logRow(
        now: Double, dt: Double, tel: Telemetry, snap: DepthSnapshot, p: ArPose, obs: FloatArray,
        mode: Mode, frame: String, loopStart: Double,
    ): Map<String, Any?> {
        val b = snap.buckets
        val auto = mode == Mode.AUTO
        return linkedMapOf(
            "start" to stepStart, "now" to now, "dt" to dt,
            "telemetry" to listOf(tel.seq, tel.speedMps, tel.steerDeg, tel.usFrontM, tel.usLeftM, tel.usRightM, tel.usBackM, tel.flags),
            "ranges" to b.ranges, "fresh" to b.fresh.toList(), "fov" to bundle.depth.fovRad, "stamp" to snap.stampNs / 1e9,
            "image_pose" to pose(snap.pose), "pose" to pose(p),
            "pin" to stepPin,
            "obs" to obs, "action" to if (auto) lastAction else null,
            "did" to controller.didLast, "frame" to frame.trim(),
            "mode" to mode.name, "source" to arbiter.source.name, "steer" to controller.lastSteer, "throttle" to controller.lastThrottle,
            "fresh_n" to b.fresh.count { it }, "depth_age_ms" to (now - snap.stampNs / 1e9) * 1000,
            "step_ms" to (nowS() - loopStart) * 1000, "infer_ms" to if (auto) inferMs else 0.0,
        )
    }

    companion object {
        const val TAG = "CarControl"
        const val BRAKE = 0.3
        /** Seconds of depth silence tolerated. Depth-from-motion is empty at a standstill, so this is generous. */
        const val DEPTH_STALE = 1.5
    }
}
