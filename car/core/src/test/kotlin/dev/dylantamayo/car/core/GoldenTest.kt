package dev.dylantamayo.car.core

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.io.File
import java.util.zip.GZIPInputStream

/**
 * Replays the step dump `python -m selfdrive.link.golden` wrote: the Python controller's inputs and
 * outputs, step by step. The port must rebuild every observation and every `$C` frame.
 */
class GoldenTest {
    private class Row(val j: Any?) {
        val start get() = j.bool("start")
        val now get() = j.num("now")
        val dt get() = j.num("dt")
        val telemetry get() = j.str("telemetry")
        val seed get() = j.int("seed")
        val frame get() = j.str("frame")
        val did get() = j.int("did")
        val obs get() = j.list("obs").map { (it as Double).toFloat() }
        val action get() = j.list("action").map { (it as Double).toFloat() }.toFloatArray()
        fun pose(key: String): ArPose {
            val p = j.list(key)
            return ArPose(p[0] as Double, p[1] as Double, p[2] as Double, p[3] as Double, p[4] as Double,
                p[5] as Double, p[6] as Double, p[7] as Boolean)
        }
        fun image() = DepthImage(
            j.list("ranges").map { it as Double }.toDoubleArray(),
            j.list("fresh").map { it as Boolean }.toBooleanArray(),
            j.num("fov"), j.num("stamp"), pose("image_pose"),
        )
        fun pin(): DoubleArray? = (j as Map<*, *>)["pin"]?.let { p -> (p as List<*>).map { it as Double }.toDoubleArray() }
    }

    private fun load(): Pair<ModelBundle, List<Row>> {
        val stream = checkNotNull(javaClass.getResourceAsStream("/golden/demo.jsonl.gz"))
        val lines = GZIPInputStream(stream).bufferedReader().readLines()
        val head = Json.parse(lines[0]).obj("bundle")
        return ModelBundle.fromJson(head) to lines.drop(1).map { Row(Json.parse(it)) }
    }

    private fun replay(policyFor: (Row) -> Policy?, check: (Row, FloatArray, String) -> Unit) {
        val (bundle, rows) = load()
        var recorded: FloatArray = FloatArray(2)
        val policy = Policy { recorded }
        val controller = PhoneController(bundle, policy)
        for (r in rows) {
            val obs = controller.observe(
                Protocol.decodeTelemetry(r.telemetry), r.image(), r.pose("pose"), r.pin(), r.now, r.dt, r.start,
            )
            recorded = r.action
            val frame = controller.actAuto(obs)
            check(r, obs, frame)
        }
    }

    @Test
    fun observationsAndFramesMatchPython() {
        var steps = 0
        var worst = 0.0
        var worstAt = ""
        replay({ null }) { r, obs, frame ->
            steps++
            assertEquals(r.obs.size, obs.size)
            for (i in obs.indices) {
                val d = Math.abs(obs[i] - r.obs[i]).toDouble()
                if (d > worst) { worst = d; worstAt = "seed ${r.seed} step $steps index $i" }
            }
            assertEquals(r.frame, frame.trim(), "frame at seed ${r.seed} step $steps")
        }
        assertTrue(steps > 500)
        assertTrue(worst < 1e-5, "largest observation difference $worst at $worstAt")
    }
}

class OnnxPolicyTest {
    @Test
    fun jvmRuntimeAgreesWithPythonOnTheRecordedObservations() {
        val model = java.io.File("../android/src/main/assets/models/waypoint_s2_patience.onnx").readBytes()
        val stream = checkNotNull(javaClass.getResourceAsStream("/golden/demo.jsonl.gz"))
        val rows = java.util.zip.GZIPInputStream(stream).bufferedReader().readLines().drop(1).take(250)
        OnnxPolicy(model).use { policy ->
            var worst = 0.0
            for (line in rows) {
                val j = Json.parse(line)
                val obs = j.list("obs").map { (it as Double).toFloat() }.toFloatArray()
                val want = j.list("action").map { it as Double }
                val got = policy.run(obs)
                for (k in 0..1) worst = maxOf(worst, Math.abs(got[k] - want[k]))
            }
            assertTrue(worst < 1e-4, "largest action difference $worst")
        }
    }
}
