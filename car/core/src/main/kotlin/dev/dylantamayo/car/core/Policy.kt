package dev.dylantamayo.car.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession

/** Observation in, [steer, throttle] out. */
fun interface Policy {
    fun run(obs: FloatArray): FloatArray
}

/** The exported graph (export/to_onnx.py): one input named "observation", clipped actions out. */
class OnnxPolicy(model: ByteArray) : Policy, AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val session: OrtSession = env.createSession(
        model, OrtSession.SessionOptions().apply { setIntraOpNumThreads(1) },
    )

    override fun run(obs: FloatArray): FloatArray {
        OnnxTensor.createTensor(env, arrayOf(obs)).use { input ->
            session.run(mapOf("observation" to input)).use { out ->
                @Suppress("UNCHECKED_CAST")
                return (out[0].value as Array<FloatArray>)[0]
            }
        }
    }

    override fun close() = session.close()
}
