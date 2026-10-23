package dev.dylantamayo.car.core

/** Every constant the policy and shield depend on, read from the `<name>.json` bundle. */
data class ObsConfig(
    val nDepth: Int, val nUltrasonic: Int, val frameStack: Int,
    val normDepthMax: Double, val normUltraMax: Double, val normSpeedMax: Double, val normSteerMax: Double,
    val memorySectors: Int, val memorySeconds: Double, val normMemoryMax: Double,
    val goalBlock: Boolean, val normGoalMax: Double,
    val goalPatience: Boolean, val normPatienceMax: Double, val patienceGain: Double,
) {
    val perFrame get() = nDepth + 1 + nUltrasonic + 4
    val goalSize get() = if (!goalBlock) 0 else if (goalPatience) 4 else 3
    val size get() = perFrame * frameStack + 2 * memorySectors + goalSize
}

data class DepthConfig(
    val fovRad: Double, val nBuckets: Int, val maxRange: Double, val minRange: Double,
    val mountForward: Double, val speedRef: Double,
)

data class UltrasonicConfig(
    val names: List<String>, val maxRange: Double,
    val mounts: List<DoubleArray>, val anglesRad: DoubleArray,
)

data class CarConfig(val maxSteerRad: Double, val maxSpeedFwd: Double, val maxSpeedRev: Double)

data class ShieldConfig(
    val enabled: Boolean, val margin: Double, val horizon: Double, val floor: Double,
    val brake: Double, val slack: Double,
    val unstickAfter: Double, val unstickFor: Double, val unstickThrottle: Double, val unstickSpeed: Double,
)

data class ModelBundle(
    val onnx: String, val obsSize: Int, val dt: Double,
    val obs: ObsConfig, val depth: DepthConfig, val ultrasonic: UltrasonicConfig,
    val car: CarConfig, val shield: ShieldConfig, val goalRadius: Double,
) {
    companion object {
        const val SCHEMA = 1

        fun parse(text: String): ModelBundle = fromJson(Json.parse(text))

        fun fromJson(j: Any?): ModelBundle {
            val schema = j.int("schema")
            require(schema == SCHEMA) { "bundle schema $schema is not one this app reads ($SCHEMA)" }
            val o = j.obj("obs")
            val d = j.obj("depth")
            val u = j.obj("ultrasonic")
            val c = j.obj("car")
            val s = j.obj("shield")
            val obs = ObsConfig(
                o.int("n_depth"), o.int("n_ultrasonic"), o.int("frame_stack"),
                o.num("norm_depth_max"), o.num("norm_ultra_max"), o.num("norm_speed_max"), o.num("norm_steer_max"),
                o.int("memory_sectors"), o.num("memory_seconds"), o.num("norm_memory_max"),
                o.bool("goal_block"), o.num("norm_goal_max"),
                o.bool("goal_patience"), o.num("norm_patience_max"), o.num("patience_gain"),
            )
            val bundle = ModelBundle(
                onnx = j.str("onnx"), obsSize = j.int("obs_size"), dt = j.num("dt"),
                obs = obs,
                depth = DepthConfig(
                    d.num("fov_rad"), d.int("n_buckets"), d.num("max_range"), d.num("min_range"),
                    d.num("mount_forward"), d.num("speed_ref"),
                ),
                ultrasonic = UltrasonicConfig(
                    u.list("names").map { it as String }, u.num("max_range"),
                    u.list("mounts").map { m -> (m as List<*>).map { it as Double }.toDoubleArray() },
                    u.list("angles_rad").map { it as Double }.toDoubleArray(),
                ),
                car = CarConfig(c.num("max_steer_rad"), c.num("max_speed_fwd"), c.num("max_speed_rev")),
                shield = ShieldConfig(
                    s.bool("enabled"), s.num("margin"), s.num("horizon"), s.num("floor"),
                    s.num("brake"), s.num("slack"),
                    s.num("unstick_after"), s.num("unstick_for"), s.num("unstick_throttle"),
                    s.num("unstick_speed"),
                ),
                goalRadius = j.obj("goal").num("radius"),
            )
            require(bundle.obsSize == obs.size) { "bundle says ${bundle.obsSize} inputs but its layout builds ${obs.size}" }
            return bundle
        }
    }
}
