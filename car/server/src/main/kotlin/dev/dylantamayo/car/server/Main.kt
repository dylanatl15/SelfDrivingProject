package dev.dylantamayo.car.server

import dev.dylantamayo.car.hub.FileAssets
import dev.dylantamayo.car.hub.Hub
import dev.dylantamayo.car.hub.HubConfig
import dev.dylantamayo.car.hub.Users
import dev.dylantamayo.car.hub.hubModule
import io.ktor.server.engine.embeddedServer
import io.ktor.server.netty.Netty
import java.io.File

private fun env(name: String, default: String? = null) =
    System.getenv(name) ?: default ?: error("$name is not set")

fun main(args: Array<String>) {
    val usersFile = File(env("USERS_FILE", "users.txt"))
    if (args.firstOrNull() == "adduser") {
        val name = args.getOrNull(1) ?: error("usage: adduser <name>")
        val pass = System.getenv("CAR_PASSWORD") ?: String(System.console()?.readPassword("Password: ") ?: error("set CAR_PASSWORD or run on a terminal"))
        Users(usersFile).add(name, pass)
        println("added $name")
        return
    }
    val cfg = HubConfig(
        web = FileAssets(File(env("WEB_DIR", "web"))),
        users = Users(usersFile),
        sessionKey = env("SESSION_KEY"),
        carToken = env("CAR_TOKEN"),
        secureCookie = env("SECURE_COOKIE", "true") == "true",
    )
    require(cfg.sessionKey.length >= 32) { "SESSION_KEY needs at least 32 characters" }
    require(cfg.carToken.length >= 24) { "CAR_TOKEN needs at least 24 characters" }
    embeddedServer(Netty, port = env("PORT", "8081").toInt(), host = "0.0.0.0") { hubModule(cfg, Hub(publicVideo = env("PUBLIC_VIDEO", "true") == "true")) }.start(wait = true)
}
