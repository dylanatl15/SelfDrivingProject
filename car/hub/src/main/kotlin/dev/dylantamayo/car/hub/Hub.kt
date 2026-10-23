package dev.dylantamayo.car.hub

import dev.dylantamayo.car.core.Carlink
import dev.dylantamayo.car.core.Json
import kotlinx.coroutines.channels.Channel

/** One outgoing WebSocket frame. */
sealed class Out {
    class Text(val text: String) : Out()
    class Bin(val bytes: ByteArray) : Out()
}

/** A browser on `/ws/view`. [user] is null when logged out. */
class Viewer(val id: Int, val user: String?, queue: Int = 64) {
    val out = Channel<Out>(queue)
    var format = "h264"
    /** Set when the queue overflowed: wait for the next keyframe before sending video again. */
    internal var needKey = true

    internal fun text(s: String) { out.trySend(Out.Text(s)) }
}

/**
 * Fan-out between the one car and its viewers. The phone is the authority on modes and the
 * lease; the hub authenticates, tags, filters by [Carlink.vet], and drops video for slow viewers.
 */
class Hub(private val maxViewers: Int = 50, publicVideo: Boolean = false) {
    private val viewers = LinkedHashSet<Viewer>()
    private var nextId = 1
    private var car: Channel<String>? = null
    private var hello: String? = null
    private var state: String? = null
    private var driver: String? = null
    private var public = publicVideo
    private var wanted = ""

    /** The text frames bound for the phone; null when it is not connected. */
    @Synchronized fun carConnected(toCar: Channel<String>) {
        car?.close()
        car = toCar
        wanted = ""
        pushWanted()
        users?.let { toCar.trySend(it) }
    }

    @Synchronized fun carGone(toCar: Channel<String>) {
        if (car !== toCar) return
        car = null; hello = null; state = null; driver = null; wanted = ""
        broadcast(Carlink.message("event", "kind" to "car_offline"))
    }

    val online @Synchronized get() = car != null

    private var users: String? = null

    /** The user list (names and bcrypt hashes) the phone keeps for offline logins. */
    @Synchronized fun setUsers(json: String) { users = json; car?.trySend(json) }

    @Synchronized fun addViewer(user: String?): Viewer? {
        if (viewers.size >= maxViewers) return null
        val v = Viewer(nextId++, user)
        viewers += v
        hello?.let { v.text(it) }
        state?.let { v.text(it) }
        v.text(Carlink.message("session", "user" to user, "online" to (car != null), "public" to public))
        pushWanted()
        return v
    }

    @Synchronized fun removeViewer(v: Viewer) {
        viewers -= v
        v.out.close()
        if (driver != null && driver == v.user && viewers.none { it.user == v.user }) {
            car?.trySend(Carlink.message("lease", "take" to false, "user" to v.user))
        }
        pushWanted()
    }

    /** A text frame from the phone. */
    @Synchronized fun fromCar(text: String) {
        val m = try { Json.parse(text) as? Map<*, *> } catch (e: IllegalArgumentException) { null } ?: return
        when (m["type"]) {
            "hello" -> hello = text
            "state" -> { state = text; driver = m["driver"] as? String }
            "public" -> public = m["viewing"] == true
        }
        broadcast(text)
    }

    /** A viewer's text frame. Returns a refusal reason, or null when forwarded or handled. */
    @Synchronized fun fromViewer(v: Viewer, text: String): String? {
        val m = Carlink.tag(text, v.user) ?: return "bad message"
        val type = m["type"] as String
        val why = Carlink.vet(type, v.user, v.user != null && v.user == driver)
        if (why != null) {
            v.text(Carlink.message("event", "kind" to "refused", "what" to type, "why" to why))
            return why
        }
        when (type) {
            "ping" -> { v.text(Carlink.message("pong", "n" to m["n"], "hub_ms" to System.currentTimeMillis())); return null }
            "video" -> {
                v.format = if (m["format"] == "jpeg") "jpeg" else "h264"
                v.needKey = true
                pushWanted()
                car?.trySend(Carlink.message("keyframe"))
                return null
            }
            "public" -> { if (m["viewing"] is Boolean) public = m["viewing"] as Boolean }
        }
        val c = car ?: run {
            v.text(Carlink.message("event", "kind" to "refused", "what" to type, "why" to "car offline"))
            return "car offline"
        }
        c.trySend(Json.stringify(m))
        return null
    }

    /** A binary video frame from the phone (plan 7.10 framing). */
    @Synchronized fun videoFromCar(bytes: ByteArray) {
        if (bytes.size < 9) return
        val kind = bytes[0].toInt()
        val jpeg = kind == 4
        val key = kind == 1 || kind == 2 || jpeg
        var starved = false
        for (v in viewers) {
            if (!canSee(v) || (v.format == "jpeg") != jpeg) continue
            if (v.needKey && !key) continue
            if (v.out.trySend(Out.Bin(bytes)).isSuccess) { if (key && kind != 1) v.needKey = false } else {
                v.needKey = true; starved = true
            }
        }
        if (starved) car?.trySend(Carlink.message("keyframe"))
    }

    private fun canSee(v: Viewer) = public || v.user != null

    private fun broadcast(text: String) { for (v in viewers) v.text(text) }

    private fun pushWanted() {
        val c = car ?: return
        val h = viewers.any { canSee(it) && it.format == "h264" }
        val j = viewers.any { canSee(it) && it.format == "jpeg" }
        val w = "$h/$j"
        if (w == wanted) return
        wanted = w
        c.trySend(Carlink.message("video_want", "h264" to h, "jpeg" to j))
    }
}
