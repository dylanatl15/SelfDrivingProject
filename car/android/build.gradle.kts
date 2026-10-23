plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

// The browser app (car/web) rides in the APK so the phone can serve it itself.
val webAssets = layout.buildDirectory.dir("generated/web-assets")
val copyWeb by tasks.registering(Copy::class) {
    from(rootProject.file("web"))
    into(webAssets.map { it.dir("web") })
}
tasks.matching { it.name.startsWith("merge") && it.name.endsWith("Assets") }.configureEach { dependsOn(copyWeb) }

android {
    namespace = "dev.dylantamayo.car"
    compileSdk = 35

    defaultConfig {
        applicationId = "dev.dylantamayo.car"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    // The ONNX files are ~400 KB and already compressed; never let aapt gzip them.
    androidResources { noCompress += listOf("onnx") }

    sourceSets["main"].assets.srcDir(webAssets)
    packaging { resources.excludes += listOf("META-INF/INDEX.LIST", "META-INF/io.netty.versions.properties", "META-INF/*.kotlin_module", "META-INF/{AL2.0,LGPL2.1}") }
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(project(":core"))
    implementation(project(":hub"))
    implementation(libs.ktor.server.cio)
    implementation(libs.ktor.client.cio)
    implementation(libs.ktor.client.websockets)
    implementation(libs.slf4j.nop)
    implementation(libs.coroutines.android)
    implementation(libs.arcore)
    implementation(libs.onnxruntime.android)
    implementation(libs.usb.serial)
}
