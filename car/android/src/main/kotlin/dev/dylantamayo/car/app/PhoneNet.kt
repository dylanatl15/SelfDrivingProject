package dev.dylantamayo.car.app

import android.content.Context
import android.os.SystemClock
import android.util.Log
import dev.dylantamayo.car.core.BridgeScene
import dev.dylantamayo.car.core.CarBridge
import dev.dylantamayo.car.core.Carlink
import dev.dylantamayo.car.core.ControlState
import dev.dylantamayo.car.core.Extras
import dev.dylantamayo.car.core.FloorRay
import dev.dylantamayo.car.core.Json
import dev.dylantamayo.car.core.Request
import dev.dylantamayo.car.core.wrapAngle
import dev.dylantamayo.car.hub.Hub
import dev.dylantamayo.car.hub.HubConfig
import dev.dylantamayo.car.hub.Users
import dev.dylantamayo.car.hub.WebAssets
import dev.dylantamayo.car.hub.hubModule
import io.ktor.client.HttpClient
import io.ktor.client.engine.cio.CIO
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.client.plugins.websocket.webSocket
import io.ktor.client.request.header
import io.ktor.server.cio.CIO as ServerCIO
import io.ktor.server.engine.EmbeddedServer
import io.ktor.server.engine.embeddedServer
import io.ktor.websocket.Frame
import io.ktor.websocket.readText
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File
import java.net.Inet4Address
import java.net.NetworkInterface
import java.security.SecureRandom
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/**
 * The phone's network face (docs/carlink.md): a local hub the browser app is served from, an optional
 * uplink to the public hub, and the video pipeline. Everything funnels through one [CarBridge].
 */
class PhoneNet(
    private val ctx: Context,
    private val control: ControlLoop,
    private val runner: ArRunner,
    private val mountForward: Double,
    private val model: String,
    private val port: Int = 8080,
) {
    /** One place that wants video: the local hub, or the uplink. */
    private class Link { @Volatile var h264 = false; @Volatile var jpeg = false }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val prefs = ctx.getSharedPreferences("net", Context.MODE_PRIVATE)
    private val local = Link()
    private val remote = Link()
    private val hub = Hub(publicVideo = true)
    private val lock = Any()
    private var server: EmbeddedServer<*, *>? = null

    private val rText = Channel<String>(128, BufferOverflow.DROP_OLDEST)
    private val rVideo = Channel<ByteArray>(6)
    @Volatile private var remoteNeedKey = true
    @Volatile var remoteUp = false
        private set

    private val camHeight get() = runner.params.camHeight

    private val scene = object : BridgeScene {
        override fun now() = SystemClock.elapsedRealtimeNanos() / 1e9
        override fun tapToFloor(u: Double, v: Double, frameT: Long): DoubleArray? {
            val view = runner.cameraView ?: return null
            val pose = (if (frameT > 0) runner.poseAt(frameT) else runner.latestPose) ?: return null
            val w = FloorRay.tap(u, v, pose, view, camHeight) ?: return null
            return doubleArrayOf(w[0], -w[1])
        }
        override fun carToFloor(dx: Double, dy: Double): DoubleArray? {
            val (x, y, th) = runner.latestPose?.floorPose(mountForward) ?: return null
            return doubleArrayOf(x + dx * cos(th) - dy * sin(th), y + dx * sin(th) + dy * cos(th))
        }
        override fun floorToImage(x: Double, y: Double): DoubleArray? {
            val view = runner.cameraView ?: return null
            val pose = runner.latestPose ?: return null
            val uv = FloorRay.project(x, -y, pose, view, camHeight) ?: return null
            return if (uv[0] in 0.0..1.0 && uv[1] in 0.0..1.0) uv else null
        }
    }
    private val bridge = CarBridge(control.requests, scene, model = model)

    private val video = VideoPipeline(
        emit = { publishVideo(it) },
        wantH264 = { local.h264 || remote.h264 },
        wantJpeg = { local.jpeg || remote.jpeg },
    )

    /** Shown on the HUD: where to point a browser, and the first-run password. */
    @Volatile var banner = ""
        private set

    init {
        runner.frameSink = { nv12, w, h, us -> video.offer(nv12, w, h, us) }
    }

    fun start() {
        val users = Users(File(ctx.filesDir, "users.txt"))
        if (users.toCarJson().contains("{}")) {
            val pw = random(10)
            users.add("car", pw)
            File(ctx.filesDir, "first_login.txt").writeText("user car\npassword $pw\n")
        }
        val first = File(ctx.filesDir, "first_login.txt").takeIf { it.exists() }?.readText()?.replace("\n", "  ") ?: ""
        val cfg = HubConfig(
            web = WebAssets { path ->
                try { ctx.assets.open("web/$path").use { it.readBytes() } } catch (e: java.io.FileNotFoundException) { null }
            },
            users = users,
            sessionKey = secret("session_key", 48),
            carToken = secret("car_token", 32),
            secureCookie = false,
        )
        server = embeddedServer(ServerCIO, port = port, host = "0.0.0.0") { hubModule(cfg, hub) }.also { it.start(wait = false) }
        banner = addresses().joinToString("  ") { "http://$it:$port" } + (if (first.isNotEmpty()) "\nlogin: $first" else "")
        Log.i(TAG, "serving $banner")

        val toCar = Channel<String>(256)
        hub.carConnected(toCar)
        scope.launch { for (t in toCar) handle(local, t) }
        publishText(bridge.hello())

        scope.launch { ticker() }
        val url = prefs.getString("hub_url", "") ?: ""
        val token = prefs.getString("hub_token", "") ?: ""
        if (url.isNotBlank() && token.isNotBlank()) scope.launch { uplink(url.trimEnd('/'), token) }
    }

    fun stop() {
        runner.frameSink = null
        video.close()
        server?.stop(200, 500)
        scope.cancel()
    }

    /** `adb shell am broadcast ... --es cmd hub --es url https://car.example --es token ...` then restart the app. */
    fun configureHub(url: String, token: String) { prefs.edit().putString("hub_url", url).putString("hub_token", token).apply() }

    fun addUser(name: String, pass: String) = Users(File(ctx.filesDir, "users.txt")).add(name, pass).also {
        hub.setUsers(Users(File(ctx.filesDir, "users.txt")).toCarJson())
    }

    private fun secret(key: String, n: Int): String =
        prefs.getString(key, null) ?: random(n).also { prefs.edit().putString(key, it).apply() }

    private fun random(n: Int): String {
        val chars = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        val r = SecureRandom()
        return String(CharArray(n) { chars[r.nextInt(chars.length)] })
    }

    private fun addresses(): List<String> = try {
        NetworkInterface.getNetworkInterfaces().toList().filter { it.isUp && !it.isLoopback }
            .flatMap { it.inetAddresses.toList() }.filterIsInstance<Inet4Address>().map { it.hostAddress ?: "" }
    } catch (e: Exception) { emptyList() }

    // ---- messages ----

    private fun handle(link: Link, text: String) {
        val replies = synchronized(lock) {
            val m = try { Json.parse(text) as? Map<*, *> } catch (e: IllegalArgumentException) { null } ?: return
            when (m["type"]) {
                "video_want" -> { link.h264 = m["h264"] == true; link.jpeg = m["jpeg"] == true; if (link.h264 || link.jpeg) video.requestKeyframe(); return }
                "keyframe" -> { video.requestKeyframe(); return }
                "users" -> if (link === remote) return
            }
            try { bridge.onMessage(text) } catch (e: Exception) { Log.e(TAG, "bridge: $e"); emptyList() }
        }
        for (r in replies) publishText(r)
    }

    private fun publishText(t: String) {
        hub.fromCar(t)
        rText.trySend(t)
    }

    private fun publishVideo(b: ByteArray) {
        hub.videoFromCar(b)
        if (!remoteUp) return
        val kind = b[0].toInt()
        if (remoteNeedKey && kind == 3) return
        if (rVideo.trySend(b).isSuccess) { if (kind == 2) remoteNeedKey = false }
        else { remoteNeedKey = true; video.requestKeyframe() }
    }

    private suspend fun ticker() {
        val trail = ArrayList<DoubleArray>()
        var n = 0
        while (scope.isActive) {
            delay(100)
            val cs = control.state.get() ?: continue
            val snap = runner.snapshot.get()
            val pose = runner.latestPose?.floorPose(mountForward)
            var range: Double? = null; var bearing: Double? = null
            if (pose != null && cs.goals.isNotEmpty()) {
                val g = cs.goals[0]
                val dx = g[0] - pose.first; val dy = -g[2] - pose.second
                range = hypot(dx, dy); bearing = wrapAngle(atan2(dy, dx) - pose.third)
            }
            if (n % 5 == 0 && pose != null) { trail.add(doubleArrayOf(pose.first, pose.second)); if (trail.size > 400) trail.removeAt(0) }
            val x = Extras(
                depth = snap?.buckets?.ranges ?: DoubleArray(0), depthFresh = snap?.buckets?.fresh ?: BooleanArray(0),
                goalRange = range, goalBearing = bearing, pose = pose, trail = trail.toList(),
            )
            val out = synchronized(lock) { bridge.state(cs, x) + (if (n % 5 == 0) listOf(bridge.map(cs, x)) else emptyList()) }
            for (t in out) publishText(t)
            n++
        }
    }

    // ---- uplink ----

    private suspend fun uplink(base: String, token: String) {
        val ws = base.replaceFirst("https://", "wss://").replaceFirst("http://", "ws://")
        val client = HttpClient(CIO) { install(WebSockets) { pingIntervalMillis = 15_000 } }
        var backoff = 1000L
        while (scope.isActive) {
            try {
                coroutineScope {
                    val videoJob = launch {
                        while (true) {
                            try {
                                client.webSocket("$ws/ws/car/video", request = { header("Authorization", "Bearer $token") }) {
                                    remoteNeedKey = true; video.requestKeyframe()
                                    for (b in rVideo) send(Frame.Binary(true, b))
                                }
                            } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w(TAG, "video uplink: $e") }
                            delay(2000)
                        }
                    }
                    try {
                        client.webSocket("$ws/ws/car", request = { header("Authorization", "Bearer $token") }) {
                            Log.i(TAG, "uplink up")
                            backoff = 1000; remoteUp = true
                            send(Frame.Text(bridge.hello()))
                            val pump = launch { for (t in rText) send(Frame.Text(t)) }
                            try { for (f in incoming) if (f is Frame.Text) handle(remote, f.readText()) } finally { pump.cancel() }
                        }
                    } finally {
                        remoteUp = false; remote.h264 = false; remote.jpeg = false
                        videoJob.cancel()
                    }
                }
            } catch (e: CancellationException) { throw e } catch (e: Exception) { Log.w(TAG, "uplink: $e") }
            delay(backoff)
            backoff = minOf(backoff * 2, 15_000)
        }
        client.close()
    }

    companion object { const val TAG = "CarNet" }
}
