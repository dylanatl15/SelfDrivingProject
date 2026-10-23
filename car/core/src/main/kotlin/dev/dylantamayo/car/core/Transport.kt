package dev.dylantamayo.car.core

/** The serial link to the ESP32 (docs/phone-app-plan.md 7.5). Implementations call `onLine` from their own thread. */
interface CarTransport {
    /** Write one complete `$C...` line, newline included. */
    fun write(line: String)
    fun setListener(onLine: (String) -> Unit)
    val connected: Boolean
    fun close()
}

/**
 * Splits a byte stream into newline-terminated lines. Overlong garbage is dropped, so a
 * stuck line cannot grow without bound.
 */
class LineAssembler(private val maxLen: Int = 256) {
    private val sb = StringBuilder()
    fun feed(bytes: ByteArray, n: Int, out: (String) -> Unit) {
        for (i in 0 until n) {
            val ch = (bytes[i].toInt() and 0xFF).toChar()
            if (ch == '\n') {
                if (sb.isNotEmpty()) out(sb.toString().trimEnd('\r'))
                sb.setLength(0)
            } else if (sb.length < maxLen) sb.append(ch) else sb.setLength(0)
        }
    }
}

/** What the HUD wants to know about the link. */
class LinkStats {
    @Volatile var telemetry = 0; @Volatile var badCrc = 0; @Volatile var lastTelemetryAt = Double.NEGATIVE_INFINITY
    @Volatile var last: Telemetry? = null

    /** Decode one received line, counting bad frames and never acting on them. */
    fun accept(line: String, now: Double): Telemetry? = try {
        Protocol.decodeTelemetry(line).also { telemetry++; last = it; lastTelemetryAt = now }
    } catch (e: ProtocolError) { badCrc++; null }

    fun silent(now: Double) = now - lastTelemetryAt > 0.5
}

/**
 * The ESP32 in software: a kinematic echo with the firmware's 200 ms failsafe, so modes, gamepad
 * and web control can be built before the firmware exists. Call [step] each control period.
 */
class SimEsp32Transport(private val noEncoder: Boolean = false, private val maxSteerDeg: Double = 28.0) : CarTransport {
    private var listener: ((String) -> Unit)? = null
    private var cmdThrottle = 0.0
    private var cmdSteer = 0.0
    private var sinceCmd = Double.POSITIVE_INFINITY
    private var speed = 0.0
    private var steer = 0.0
    private var seq = 0
    var closed = false; private set
    override val connected get() = !closed

    override fun setListener(onLine: (String) -> Unit) { listener = onLine }
    override fun close() { closed = true }

    override fun write(line: String) {
        val c = try { Protocol.decodeCommand(line.trimEnd()) } catch (e: ProtocolError) { return }
        cmdThrottle = c.throttle.coerceIn(-1.0, 1.0)
        cmdSteer = c.steerDeg.coerceIn(-maxSteerDeg, maxSteerDeg)
        sinceCmd = 0.0
    }

    val speedNow get() = speed

    /** Advance `dt` seconds and emit one `$T`. */
    fun step(dt: Double) {
        sinceCmd += dt
        val failsafe = sinceCmd > Protocol.FAILSAFE_TIMEOUT_MS / 1000.0
        val throttle = if (failsafe) 0.0 else cmdThrottle
        val target = if (throttle >= 0) throttle * 1.5 else throttle * 0.6
        speed += (target - speed) * (1 - Math.exp(-dt / 0.25))
        val step = 200.0 * dt
        steer += (cmdSteer - steer).coerceIn(-step, step)
        var flags = 0
        if (failsafe) flags = flags or Protocol.FLAG_FAILSAFE
        if (noEncoder) flags = flags or Protocol.FLAG_NO_ENCODER
        seq = (seq + 1) and 0xFFFF
        listener?.invoke(Protocol.encodeTelemetry(Telemetry(seq, if (noEncoder) 0.0 else speed, steer, -1.0, -1.0, -1.0, -1.0, flags)))
    }
}
