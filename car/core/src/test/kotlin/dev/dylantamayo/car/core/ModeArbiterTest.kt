package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNotNull
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class ModeArbiterTest {
    private val ok = Conditions(tracking = true, goalQueued = true, espUp = true, gamepadConnected = true, webHeartbeatAge = null)
    private fun arb(c: Conditions = ok) = ModeArbiter().also { it.update(0.0, c) }

    @Test fun launchesStopped() = assertEquals(Mode.STOPPED, ModeArbiter().mode)

    @Test fun estopFromAnyMode() {
        val a = arb(); a.gamepadManual(true); a.estop(); assertEquals(Mode.STOPPED, a.mode)
        assertNull(a.requestAuto(true)); a.estop(); assertEquals(Mode.STOPPED, a.mode)
    }

    @Test fun crossNeedsReleasedTriggers() {
        val a = arb()
        assertFalse(a.gamepadManual(false)); assertEquals(Mode.STOPPED, a.mode)
        assertTrue(a.gamepadManual(true)); assertEquals(Mode.MANUAL, a.mode); assertEquals(Source.GAMEPAD, a.source)
    }

    @Test fun autoFromStoppedAndManual() {
        val a = arb(); assertNull(a.requestAuto(true)); assertEquals(Mode.AUTO, a.mode)
        val b = arb(); b.gamepadManual(true); assertNull(b.requestAuto(true)); assertEquals(Mode.AUTO, b.mode)
    }

    @Test fun autoRefusals() {
        assertEquals("not tracking", arb(ok.copy(tracking = false)).requestAuto(true))
        assertEquals("no goal queued", arb(ok.copy(goalQueued = false)).requestAuto(true))
        assertEquals("ESP32 link down", arb(ok.copy(espUp = false)).requestAuto(true))
        assertEquals("nobody supervising", arb(ok.copy(gamepadConnected = false)).requestAuto(false))
        assertEquals("nobody supervising", arb(ok.copy(gamepadConnected = false, webHeartbeatAge = 1.5)).requestAuto(false))
        val a = arb(ok.copy(tracking = false)); a.requestAuto(true); assertEquals(Mode.STOPPED, a.mode)
    }

    @Test fun webAutoWithHeartbeat() {
        val a = arb(ok.copy(gamepadConnected = false, webHeartbeatAge = 0.2))
        assertNull(a.requestAuto(false)); assertEquals(Mode.AUTO, a.mode)
    }

    @Test fun webManualFromStopped() {
        val a = arb(); assertTrue(a.webManual(0.0)); assertEquals(Source.WEB, a.source)
    }

    @Test fun gamepadOutranksWeb() {
        val a = arb(); a.gamepadManual(true)
        assertFalse(a.webManual(0.0))
        assertNotNull(a.requestAuto(false)); assertEquals(Mode.MANUAL, a.mode)
    }

    @Test fun stickTakesOverFromAuto() {
        val a = arb(); a.requestAuto(true); a.gamepadTakeover()
        assertEquals(Mode.MANUAL, a.mode); assertEquals(Source.GAMEPAD, a.source)
    }

    @Test fun arrivalStops() {
        val a = arb(); a.requestAuto(true); a.arrived(); assertEquals(Mode.STOPPED, a.mode)
    }

    @Test fun trackingLossOverASecondStopsAuto() {
        val a = arb(); a.requestAuto(true)
        assertEquals(Mode.AUTO, a.update(1.0, ok.copy(tracking = false)))
        assertEquals(Mode.AUTO, a.update(1.9, ok.copy(tracking = false)))
        assertEquals(Mode.STOPPED, a.update(2.1, ok.copy(tracking = false)))
    }

    @Test fun trackingBlipUnderASecondIsFine() {
        val a = arb(); a.requestAuto(true)
        a.update(1.0, ok.copy(tracking = false)); a.update(1.5, ok)
        assertEquals(Mode.AUTO, a.update(2.4, ok.copy(tracking = false)))
    }

    @Test fun depthLossStopsAutoAndBlocksIt() {
        assertEquals("no depth", arb(ok.copy(depthOk = false)).requestAuto(true))
        val a = arb(); a.requestAuto(true)
        assertEquals(Mode.AUTO, a.update(1.0, ok.copy(depthOk = false)))
        assertEquals(Mode.STOPPED, a.update(2.1, ok.copy(depthOk = false)))
    }

    @Test fun supervisionLossStopsAuto() {
        val a = arb(ok.copy(gamepadConnected = false, webHeartbeatAge = 0.5)); a.requestAuto(false)
        assertEquals(Mode.AUTO, a.update(1.0, ok.copy(gamepadConnected = false, webHeartbeatAge = 0.9)))
        assertEquals(Mode.STOPPED, a.update(1.1, ok.copy(gamepadConnected = false, webHeartbeatAge = 1.2)))
    }

    @Test fun webDriveTimeouts() {
        val a = arb(); a.webManual(0.0)
        assertTrue(a.webThrottleLive(0.2)); assertFalse(a.webThrottleLive(0.3))
        a.webDrive(1.0); assertTrue(a.webThrottleLive(1.2))
        assertEquals(Mode.MANUAL, a.update(2.9, ok))
        assertEquals(Mode.STOPPED, a.update(3.1, ok))
    }

    @Test fun gamepadDisconnectStopsManual() {
        val a = arb(); a.gamepadManual(true)
        assertEquals(Mode.STOPPED, a.update(1.0, ok.copy(gamepadConnected = false)))
    }

    @Test fun thermalAndEspLossStopAnything() {
        val a = arb(); a.requestAuto(true); assertEquals(Mode.STOPPED, a.update(1.0, ok.copy(thermalCritical = true)))
        val b = arb(); b.gamepadManual(true); assertEquals(Mode.STOPPED, b.update(1.0, ok.copy(espUp = false)))
    }
}
