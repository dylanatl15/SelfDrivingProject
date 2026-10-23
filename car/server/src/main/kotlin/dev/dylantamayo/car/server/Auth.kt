package dev.dylantamayo.car.server

import at.favre.lib.crypto.bcrypt.BCrypt
import dev.dylantamayo.car.core.Json
import java.io.File
import java.security.MessageDigest
import java.util.Base64
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

/** Usernames with bcrypt hashes, one `name:hash` per line in [file]. */
class Users(private val file: File) {
    private val hasher = BCrypt.withDefaults()
    private val verifier = BCrypt.verifyer()
    private var table: Map<String, String> = load()
    // A hash to burn time on when the name is unknown, so a miss takes as long as a wrong password.
    private val dummy = hasher.hashToString(10, "x".toCharArray())

    private fun load(): Map<String, String> =
        if (!file.exists()) emptyMap() else file.readLines().mapNotNull {
            val i = it.indexOf(':')
            if (i <= 0 || it.startsWith("#")) null else it.substring(0, i).trim() to it.substring(i + 1).trim()
        }.toMap()

    val names get() = table.keys

    fun check(name: String, password: String): Boolean {
        val h = table[name]
        val ok = verifier.verify(password.toCharArray(), h ?: dummy).verified
        return h != null && ok
    }

    fun add(name: String, password: String) {
        require(Regex("[A-Za-z0-9_.-]{1,32}").matches(name)) { "bad user name" }
        require(password.length >= 8) { "password needs at least 8 characters" }
        table = table + (name to hasher.hashToString(12, password.toCharArray()))
        file.parentFile?.mkdirs()
        file.writeText(table.entries.joinToString("\n", postfix = "\n") { "${it.key}:${it.value}" })
    }

    /** The user list the hub pushes to the phone for offline logins (hashes only). */
    fun toCarJson(): String = Json.stringify(linkedMapOf("v" to 1, "type" to "users", "users" to table))
}

/** Signed `name.expiry.mac` cookie values. */
class Sessions(key: String, private val ttlSeconds: Long = 7 * 24 * 3600L, private val clock: () -> Long = { System.currentTimeMillis() / 1000 }) {
    private val spec = SecretKeySpec(key.toByteArray(), "HmacSHA256")
    private val b64 = Base64.getUrlEncoder().withoutPadding()

    private fun mac(s: String) = b64.encodeToString(Mac.getInstance("HmacSHA256").also { it.init(spec) }.doFinal(s.toByteArray()))

    fun issue(user: String): String {
        val body = b64.encodeToString(user.toByteArray()) + "." + (clock() + ttlSeconds)
        return "$body.${mac(body)}"
    }

    fun verify(cookie: String?): String? {
        val parts = cookie?.split('.') ?: return null
        if (parts.size != 3) return null
        val body = parts[0] + "." + parts[1]
        if (!MessageDigest.isEqual(mac(body).toByteArray(), parts[2].toByteArray())) return null
        if ((parts[1].toLongOrNull() ?: return null) < clock()) return null
        return try { String(Base64.getUrlDecoder().decode(parts[0])) } catch (e: IllegalArgumentException) { null }
    }
}

/** At most [max] failed logins per address in a sliding [windowSeconds]. */
class LoginLimiter(private val max: Int = 8, private val windowSeconds: Long = 300, private val clock: () -> Long = { System.currentTimeMillis() / 1000 }) {
    private val fails = HashMap<String, ArrayDeque<Long>>()

    @Synchronized fun allowed(ip: String): Boolean {
        val q = fails[ip] ?: return true
        while (q.isNotEmpty() && clock() - q.first() > windowSeconds) q.removeFirst()
        return q.size < max
    }

    @Synchronized fun failed(ip: String) { fails.getOrPut(ip) { ArrayDeque() }.addLast(clock()) }

    @Synchronized fun ok(ip: String) { fails.remove(ip) }
}
