plugins {
    alias(libs.plugins.kotlin.jvm)
}

kotlin {
    jvmToolchain(17)
}

// Engine-agnostic: the hub server runs it on Netty, the phone's local server on CIO.
dependencies {
    api(project(":core"))
    api(libs.coroutines.core)
    api(libs.ktor.server.core)
    api(libs.ktor.server.websockets)
    api(libs.bcrypt)
    testImplementation(libs.junit.jupiter)
    testImplementation(libs.ktor.server.test)
    testImplementation(libs.ktor.client.websockets)
    testRuntimeOnly(libs.junit.platform.launcher)
}

tasks.test {
    useJUnitPlatform()
}
