package dev.dylantamayo.car.core

import java.math.BigDecimal
import java.math.RoundingMode

/** Serial wire protocol v1 (docs/protocol.md). A port of link/protocol.py. */
object Protocol {
    const val FLAG_FAILSAFE = 0x01
    const val FLAG_NO_ENCODER = 0x02
    const val FLAG_LOW_BATTERY = 0x04
    const val FLAG_US_TIMEOUT = 0x08
    const val FLAG_OVERCURRENT = 0x10

    const val FAILSAFE_TIMEOUT_MS = 200
    const val BAUD = 115200

    fun crc8(data: ByteArray): Int {
        var crc = 0
        for (b in data) {
            crc = crc xor (b.toInt() and 0xFF)
            repeat(8) {
                crc = if (crc and 0x80 != 0) ((crc shl 1) xor 0x07) and 0xFF else (crc shl 1) and 0xFF
            }
        }
        return crc
    }

    /**
     * Python's `f"{x:.{places}f}"`: the exact binary value rounded half-even, with the sign
     * kept when the result is zero ("-0.00").
     */
    fun fixed(x: Double, places: Int): String {
        require(x.isFinite()) { "cannot encode $x" }
        val body = BigDecimal(x).setScale(places, RoundingMode.HALF_EVEN).abs().toPlainString()
        val negative = x < 0.0 || (x == 0.0 && 1.0 / x < 0.0)
        return if (negative) "-$body" else body
    }

    private fun wrap(payload: String): String =
        "$$payload*${"%02X".format(crc8(payload.toByteArray(Charsets.US_ASCII)))}\n"

    fun unwrap(line: String, expect: String): List<String> {
        val text = line.trim()
        if (!text.startsWith("$") || '*' !in text) throw ProtocolError("not a frame: $text")
        val star = text.lastIndexOf('*')
        val payload = text.substring(1, star)
        val given = text.substring(star + 1).toIntOrNull(16) ?: throw ProtocolError("bad checksum field")
        if (given != crc8(payload.toByteArray(Charsets.US_ASCII))) throw ProtocolError("CRC mismatch on $text")
        val fields = payload.split(",")
        if (fields[0] != expect) throw ProtocolError("expected a $expect frame, got ${fields[0]}")
        return fields
    }

    fun encodeCommand(c: Command): String =
        wrap("C,${c.seq and 0xFFFF},${fixed(c.steerDeg, 2)},${fixed(c.throttle, 3)}")

    fun decodeCommand(line: String): Command {
        val f = unwrap(line, "C")
        if (f.size != 4) throw ProtocolError("C frame needs 4 fields, got ${f.size}")
        try {
            return Command(f[1].toInt(), f[2].toDouble(), f[3].toDouble())
        } catch (e: NumberFormatException) {
            throw ProtocolError("unparseable C frame: $line")
        }
    }

    fun encodeTelemetry(t: Telemetry): String = wrap(
        "T,${t.seq and 0xFFFF},${fixed(t.speedMps, 3)},${fixed(t.steerDeg, 2)}," +
            "${fixed(t.usFrontM, 3)},${fixed(t.usLeftM, 3)},${fixed(t.usRightM, 3)},${fixed(t.usBackM, 3)}," +
            "%02X".format(t.flags),
    )

    fun decodeTelemetry(line: String): Telemetry {
        val f = unwrap(line, "T")
        if (f.size != 9) throw ProtocolError("T frame needs 9 fields, got ${f.size}")
        try {
            return Telemetry(
                f[1].toInt(), f[2].toDouble(), f[3].toDouble(),
                f[4].toDouble(), f[5].toDouble(), f[6].toDouble(), f[7].toDouble(), f[8].toInt(16),
            )
        } catch (e: NumberFormatException) {
            throw ProtocolError("unparseable T frame: $line")
        }
    }
}

class ProtocolError(message: String) : Exception(message)

/** Phone to ESP32. Positive steer = left, positive throttle = forward. */
data class Command(val seq: Int, val steerDeg: Double, val throttle: Double)

/** ESP32 to phone. */
data class Telemetry(
    val seq: Int,
    val speedMps: Double,
    val steerDeg: Double,
    val usFrontM: Double,
    val usLeftM: Double,
    val usRightM: Double,
    val usBackM: Double,
    val flags: Int = 0,
) {
    val failsafe get() = flags and Protocol.FLAG_FAILSAFE != 0

    fun ultrasonic(name: String): Double = when (name) {
        "front" -> usFrontM
        "left" -> usLeftM
        "right" -> usRightM
        "back" -> usBackM
        else -> error("unknown ultrasonic '$name'")
    }
}
