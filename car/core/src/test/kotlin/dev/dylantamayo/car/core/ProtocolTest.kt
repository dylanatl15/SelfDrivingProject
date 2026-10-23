package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Test

class ProtocolTest {
    // The two example frames of docs/protocol.md, pinned byte for byte in tests/test_protocol.py.
    @Test
    fun commandExample() {
        assertEquals("\$C,417,-12.50,0.800*DB\n", Protocol.encodeCommand(Command(417, -12.5, 0.8)))
        assertEquals(Command(417, -12.5, 0.8), Protocol.decodeCommand("\$C,417,-12.50,0.800*DB"))
    }

    @Test
    fun telemetryExample() {
        val t = Protocol.decodeTelemetry("\$T,417,0.842,-11.75,1.230,0.450,4.000,-1.000,02*DD")
        assertEquals(Telemetry(417, 0.842, -11.75, 1.23, 0.45, 4.0, -1.0, 2), t)
        assertEquals("\$T,417,0.842,-11.75,1.230,0.450,4.000,-1.000,02*DD\n", Protocol.encodeTelemetry(t))
    }

    @Test
    fun badCrcIsDropped() {
        assertThrows(ProtocolError::class.java) { Protocol.decodeTelemetry("\$T,417,0.842,-11.75,1.230,0.450,4.000,-1.000,02*DE") }
    }

    @Test
    fun seqWraps() {
        assertEquals("\$C,0,", Protocol.encodeCommand(Command(65536, 0.0, 0.0)).substring(0, 5))
    }

    @Test
    fun formatsLikePython() {
        // Python: f"{0.125:.2f}" = '0.12' (exact tie, half-even), f"{0.375:.2f}" = '0.38',
        // f"{2.675:.2f}" = '2.67' (the double is just below the tie), f"{-0.001:.2f}" = '-0.00'.
        assertEquals("0.12", Protocol.fixed(0.125, 2))
        assertEquals("0.38", Protocol.fixed(0.375, 2))
        assertEquals("2.67", Protocol.fixed(2.675, 2))
        assertEquals("-0.00", Protocol.fixed(-0.001, 2))
        assertEquals("-0.000", Protocol.fixed(-0.0, 3))
        assertEquals("0.800", Protocol.fixed(0.8, 3))
    }
}
