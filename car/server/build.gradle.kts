plugins {
    alias(libs.plugins.kotlin.jvm)
    application
}

kotlin {
    jvmToolchain(17)
}

application {
    mainClass.set("dev.dylantamayo.car.server.MainKt")
}

dependencies {
    implementation(project(":hub"))
    implementation(libs.ktor.server.netty)
    runtimeOnly(libs.slf4j.simple)
}
