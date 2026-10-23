package dev.dylantamayo.car.core

/** Who may send which carlink v1 message (plan section 8). Pure, so the hub and the phone share it. */
object Carlink {
    const val VERSION = 1

    /** Messages anyone may send, logged in or not. */
    private val OPEN = setOf("video", "ping")
    private val LOGGED_IN = setOf("stop", "lease")
    private val DRIVER = setOf("mode", "drive", "heartbeat", "goal", "goals_clear", "assist", "public")

    /** Null when [user] (null = logged out) holding [isDriver] may send [type]; otherwise why not. */
    fun vet(type: String, user: String?, isDriver: Boolean): String? = when {
        type in OPEN -> null
        user == null -> "login required"
        type in LOGGED_IN -> null
        type in DRIVER -> if (isDriver) null else "not the driver"
        else -> "unknown message '$type'"
    }

    /** Parses a viewer's text frame and stamps it with its sender; null when it is not carlink v1. */
    fun tag(text: String, user: String?): Map<String, Any?>? {
        val m = try { Json.parse(text) as? Map<*, *> } catch (e: IllegalArgumentException) { null } ?: return null
        if (m["v"] != VERSION.toDouble() || m["type"] !is String) return null
        @Suppress("UNCHECKED_CAST")
        return LinkedHashMap(m as Map<String, Any?>).also { it["user"] = user }
    }

    fun message(type: String, vararg fields: Pair<String, Any?>): String =
        Json.stringify(linkedMapOf<String, Any?>("v" to VERSION, "type" to type).also { it.putAll(fields) })
}

/**
 * The single web driving lease. One user holds it; others wait. A holder that has gone quiet
 * for [idleSeconds] can be replaced, so a closed laptop cannot lock everyone out.
 */
class Lease(private val idleSeconds: Double = 5.0) {
    var holder: String? = null
        private set
    private var seen = 0.0

    /** Records activity from the holder (a drive or a heartbeat). */
    fun touch(user: String, now: Double) { if (user == holder) seen = now }

    /** True when [user] holds the lease after the call. */
    fun take(user: String, now: Double): Boolean {
        val h = holder
        if (h == null || h == user || now - seen > idleSeconds) { holder = user; seen = now }
        return holder == user
    }

    fun release(user: String) { if (holder == user) holder = null }

    fun drop() { holder = null }

    /** Releases the lease if its holder has gone quiet. Returns true when it did. */
    fun expire(now: Double): Boolean {
        if (holder != null && now - seen > idleSeconds) { holder = null; return true }
        return false
    }
}
