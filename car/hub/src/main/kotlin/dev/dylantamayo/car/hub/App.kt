package dev.dylantamayo.car.hub

import io.ktor.http.ContentType
import io.ktor.http.Cookie
import io.ktor.http.HttpStatusCode
import io.ktor.server.response.respondBytes
import io.ktor.server.application.Application
import io.ktor.server.application.install
import io.ktor.server.request.header
import io.ktor.server.request.receiveText
import io.ktor.server.response.respondText
import io.ktor.server.routing.get
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import io.ktor.server.websocket.WebSockets
import io.ktor.server.websocket.pingPeriod
import io.ktor.server.websocket.timeout
import io.ktor.server.websocket.webSocket
import io.ktor.websocket.Frame
import io.ktor.websocket.close
import io.ktor.websocket.readBytes
import io.ktor.websocket.readText
import dev.dylantamayo.car.core.Json
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.launch
import java.io.File
import kotlin.time.Duration.Companion.seconds

class HubConfig(
    val web: WebAssets,
    val users: Users,
    val sessionKey: String,
    val carToken: String,
    /** Behind a TLS-terminating tunnel the cookie must be Secure; plain local runs cannot be. */
    val secureCookie: Boolean = true,
)

/** Where the web app's files come from: a directory on the hub, the APK's assets on the phone. */
fun interface WebAssets { fun read(path: String): ByteArray? }

class FileAssets(private val dir: File) : WebAssets {
    override fun read(path: String): ByteArray? {
        val f = File(dir, path).canonicalFile
        return if (f.isFile && f.path.startsWith(dir.canonicalPath + File.separator)) f.readBytes() else null
    }
}

private fun contentTypeFor(path: String) = when (path.substringAfterLast('.', "")) {
    "html" -> ContentType.Text.Html
    "js", "mjs" -> ContentType.Text.JavaScript
    "css" -> ContentType.Text.CSS
    "json" -> ContentType.Application.Json
    "svg" -> ContentType.Image.SVG
    "png" -> ContentType.Image.PNG
    else -> ContentType.Application.OctetStream
}

private const val COOKIE = "car_session"

fun Application.hubModule(cfg: HubConfig, hub: Hub = Hub()) {
    install(WebSockets) {
        pingPeriod = 15.seconds
        timeout = 45.seconds
        maxFrameSize = 4L * 1024 * 1024
    }
    val sessions = Sessions(cfg.sessionKey)
    val limiter = LoginLimiter()
    hub.setUsers(cfg.users.toCarJson())

    fun io.ktor.server.application.ApplicationCall.user() = sessions.verify(request.cookies[COOKIE])
    fun io.ktor.server.application.ApplicationCall.ip() =
        request.header("CF-Connecting-IP") ?: request.header("X-Forwarded-For")?.substringBefore(',')?.trim()
            ?: request.local.remoteHost

    routing {
        get("/{path...}") {
            val parts = call.parameters.getAll("path").orEmpty()
            val path = if (parts.isEmpty()) "index.html" else parts.joinToString("/")
            val bytes = if (".." in parts) null else cfg.web.read(path)
            if (bytes == null) call.respondText("not found", status = HttpStatusCode.NotFound)
            else call.respondBytes(bytes, contentTypeFor(path))
        }

        post("/api/login") {
            val ip = call.ip()
            if (!limiter.allowed(ip)) return@post call.respondText("""{"error":"too many attempts"}""", ContentType.Application.Json, HttpStatusCode.TooManyRequests)
            val body = try { Json.parse(call.receiveText()) as? Map<*, *> } catch (e: IllegalArgumentException) { null }
            val name = body?.get("user") as? String
            val pass = body?.get("password") as? String
            if (name == null || pass == null || !cfg.users.check(name, pass)) {
                limiter.failed(ip)
                return@post call.respondText("""{"error":"wrong user or password"}""", ContentType.Application.Json, HttpStatusCode.Unauthorized)
            }
            limiter.ok(ip)
            call.response.cookies.append(Cookie(COOKIE, sessions.issue(name), httpOnly = true, secure = cfg.secureCookie, path = "/", maxAge = 7 * 24 * 3600, extensions = mapOf("SameSite" to "Lax")))
            call.respondText(Json.stringify(mapOf("user" to name)), ContentType.Application.Json)
        }
        post("/api/logout") {
            call.response.cookies.append(Cookie(COOKIE, "", httpOnly = true, secure = cfg.secureCookie, path = "/", maxAge = 0))
            call.respondText("{}", ContentType.Application.Json)
        }
        get("/api/me") {
            call.respondText(Json.stringify(mapOf("user" to call.user(), "online" to hub.online)), ContentType.Application.Json)
        }

        webSocket("/ws/view") {
            val v = hub.addViewer(call.user()) ?: return@webSocket close()
            val sender = launch { for (o in v.out) send(if (o is Out.Text) Frame.Text(o.text) else Frame.Binary(true, (o as Out.Bin).bytes)) }
            try {
                for (f in incoming) if (f is Frame.Text) hub.fromViewer(v, f.readText())
            } finally {
                hub.removeViewer(v)
                sender.cancel()
            }
        }

        webSocket("/ws/car") {
            if (call.request.header("Authorization") != "Bearer ${cfg.carToken}") return@webSocket close()
            val toCar = Channel<String>(256)
            hub.carConnected(toCar)
            val sender = launch { for (t in toCar) send(Frame.Text(t)) }
            try {
                for (f in incoming) if (f is Frame.Text) hub.fromCar(f.readText())
            } finally {
                hub.carGone(toCar)
                sender.cancel()
            }
        }

        webSocket("/ws/car/video") {
            if (call.request.header("Authorization") != "Bearer ${cfg.carToken}") return@webSocket close()
            for (f in incoming) if (f is Frame.Binary) hub.videoFromCar(f.readBytes())
        }
    }
}
