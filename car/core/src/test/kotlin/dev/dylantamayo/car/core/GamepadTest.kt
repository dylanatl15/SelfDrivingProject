package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test

class GamepadTest {
    private val g = GamepadMapper()

    @Test fun stickRightIsNegativeSteer() {
        assertEquals(-0.5, g.steer(PadState(stickX = 0.5)), 1e-9)
        assertEquals(0.5, g.steer(PadState(stickX = -0.5)), 1e-9)
        assertEquals(0.0, g.steer(PadState(stickX = 0.05)), 1e-9)
    }

    @Test fun throttleIsR2MinusL2WithDeadzone() {
        assertEquals(0.7, g.throttle(PadState(r2 = 0.7)), 1e-9)
        assertEquals(-0.4, g.throttle(PadState(l2 = 0.4)), 1e-9)
        assertEquals(0.3, g.throttle(PadState(r2 = 0.7, l2 = 0.4)), 1e-9)
        assertEquals(0.0, g.throttle(PadState(r2 = 0.04)), 1e-9)
        assertTrue(g.triggersReleased(PadState(r2 = 0.04))); assertFalse(g.triggersReleased(PadState(l2 = 0.2)))
    }

    @Test fun takeoverPast03() {
        assertFalse(g.takeover(PadState(stickX = 0.25))); assertTrue(g.takeover(PadState(stickX = -0.31)))
        assertTrue(g.takeover(PadState(r2 = 0.4)))
    }

    @Test fun buttonsFireOnRisingEdgeOnly() {
        assertEquals(listOf(PadEvent.MANUAL), g.events(PadState(cross = true)))
        assertEquals(emptyList<PadEvent>(), g.events(PadState(cross = true)))
        assertEquals(emptyList<PadEvent>(), g.events(PadState()))
        assertEquals(listOf(PadEvent.STOP, PadEvent.AUTO, PadEvent.TOGGLE_ASSIST), g.events(PadState(circle = true, triangle = true, options = true)))
    }
}
