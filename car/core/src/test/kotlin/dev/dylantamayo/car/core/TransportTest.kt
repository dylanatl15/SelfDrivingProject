package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class TransportTest {
    @Test fun assemblerSplitsLinesAcrossReads() {
        val a = LineAssembler(); val out = ArrayList<String>()
        val s = "ab\r\ncd".toByteArray(); a.feed(s, s.size) { out.add(it) }
        val t = "ef\n\n".toByteArray(); a.feed(t, t.size) { out.add(it) }
        assertEquals(listOf("ab", "cdef"), out)
    }

    @Test fun statsCountBadFramesAndSilence() {
        val st = LinkStats()
        assertNull(st.accept("\$T,garbage*00", 1.0)); assertEquals(1, st.badCrc)
        val line = Protocol.encodeTelemetry(Telemetry(1, 0.5, 3.0, -1.0, -1.0, -1.0, -1.0))
        assertNotNull(st.accept(line.trim(), 1.0)); assertEquals(1, st.telemetry)
        assertTrue(!st.silent(1.4)); assertTrue(st.silent(1.6))
    }

    @Test fun simFollowsThrottleAndFailsafes() {
        val sim = SimEsp32Transport(); val got = ArrayList<Telemetry>()
        sim.setListener { got.add(Protocol.decodeTelemetry(it.trim())) }
        for (i in 0 until 60) {
            sim.write(Protocol.encodeCommand(Command(i, 10.0, 0.5)))
            sim.step(1.0 / 30)
        }
        assertEquals(0.75, got.last().speedMps, 0.05); assertEquals(10.0, got.last().steerDeg, 0.1)
        assertTrue(!got.last().failsafe)
        for (i in 0 until 20) sim.step(1.0 / 30)  // commands stop: past 200 ms, failsafe
        assertTrue(got.last().failsafe); assertTrue(got.last().speedMps < 0.2)
    }

    @Test fun simDropsBadFrames() {
        val sim = SimEsp32Transport(); sim.write("\$C,1,0,0.5*00"); sim.step(0.033)
        assertEquals(0.0, sim.speedNow, 1e-9)
    }
}
