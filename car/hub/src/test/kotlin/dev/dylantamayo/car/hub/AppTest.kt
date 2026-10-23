package dev.dylantamayo.car.hub

import dev.dylantamayo.car.core.Json
import io.ktor.client.plugins.websocket.WebSockets
import io.ktor.client.plugins.websocket.webSocket
import io.ktor.client.request.get
import io.ktor.client.request.header
import io.ktor.client.request.post
import io.ktor.client.request.setBody
import io.ktor.client.statement.bodyAsText
import io.ktor.http.HttpStatusCode
import io.ktor.http.setCookie
import io.ktor.server.testing.testApplication
import io.ktor.websocket.Frame
import io.ktor.websocket.readText
import kotlinx.coroutines.async
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.nio.file.Files

class AppTest {
    private val dir = Files.createTempDirectory("hub").toFile().also { it.deleteOnExit() }
    private val cfg = HubConfig(
        web = FileAssets(File(dir, "web").also { it.mkdirs(); File(it, "index.html").writeText("<html>car</html>"); File(dir, "secret.txt").writeText("x") }),
        users = Users(File(dir, "users.txt")).also { it.add("ann", "correct horse") },
        sessionKey = "s".repeat(40), carToken = "t".repeat(30), secureCookie = false,
    )

    @Test fun servesTheWebApp() = testApplication {
        application { hubModule(cfg) }
        assertEquals("<html>car</html>", client.get("/").bodyAsText())
    }

    @Test fun doesNotServeOutsideTheWebDirectory() = testApplication {
        application { hubModule(cfg) }
        assertEquals(HttpStatusCode.NotFound, client.get("/../secret.txt").status)
        assertEquals(HttpStatusCode.NotFound, client.get("/%2e%2e/secret.txt").status)
        assertEquals(HttpStatusCode.NotFound, client.get("/missing.js").status)
    }

    @Test fun loginSetsACookieAndMeReadsIt() = testApplication {
        application { hubModule(cfg) }
        val bad = client.post("/api/login") { setBody("""{"user":"ann","password":"nope"}""") }
        assertEquals(HttpStatusCode.Unauthorized, bad.status)
        val ok = client.post("/api/login") { setBody("""{"user":"ann","password":"correct horse"}""") }
        assertEquals(HttpStatusCode.OK, ok.status)
        val cookie = ok.setCookie().single { it.name == "car_session" }
        assertTrue(cookie.httpOnly)
        val me = client.get("/api/me") { header("Cookie", "car_session=${cookie.value}") }.bodyAsText()
        assertEquals("ann", (Json.parse(me) as Map<*, *>)["user"])
        assertEquals(null, (Json.parse(client.get("/api/me").bodyAsText()) as Map<*, *>)["user"])
    }

    @Test fun carWithoutTheTokenIsRefused() = testApplication {
        application { hubModule(cfg) }
        val c = createClient { install(WebSockets) }
        var got = false
        try { c.webSocket("/ws/car") { got = incoming.receiveCatching().isFailure.not() } } catch (e: Exception) { }
        assertTrue(!got)
    }

    @Test fun stateReachesViewersAndStopReachesTheCar() = testApplication {
        application { hubModule(cfg) }
        val c = createClient { install(WebSockets) }
        val sess = client.post("/api/login") { setBody("""{"user":"ann","password":"correct horse"}""") }
            .setCookie().single { it.name == "car_session" }.value
        kotlinx.coroutines.coroutineScope {
        val car = async {
            c.webSocket("/ws/car", request = { header("Authorization", "Bearer ${cfg.carToken}") }) {
                send(Frame.Text("""{"v":1,"type":"state","driver":null,"mode":"STOPPED"}"""))
                withTimeout(5000) {
                    while (true) {
                        val t = (incoming.receive() as Frame.Text).readText()
                        if ((Json.parse(t) as Map<*, *>)["type"] == "stop") { assertTrue(t.contains("\"user\":\"ann\"")); return@withTimeout }
                    }
                }
            }
        }
        withTimeout(10000) {
            c.webSocket("/ws/view", request = { header("Cookie", "car_session=$sess") }) {
                var sawState = false
                while (!sawState) {
                    val t = (incoming.receive() as Frame.Text).readText()
                    sawState = (Json.parse(t) as Map<*, *>)["type"] == "state"
                    if (!sawState) kotlinx.coroutines.delay(50)
                }
                send(Frame.Text("""{"v":1,"type":"stop"}"""))
            }
            car.await()
        }
        }
    }
}
