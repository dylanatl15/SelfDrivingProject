package dev.dylantamayo.car.core

import org.junit.jupiter.api.Test

class CoreInfoTest {
    @Test
    fun versionIsSet() {
        check(CoreInfo.VERSION.isNotBlank())
    }
}
