plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
}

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
}

kotlin {
    jvmToolchain(17)
}

dependencies {
    implementation(project(":core"))
    implementation(libs.coroutines.android)
    implementation(libs.arcore)
    implementation(libs.onnxruntime.android)
    implementation(libs.usb.serial)
}
