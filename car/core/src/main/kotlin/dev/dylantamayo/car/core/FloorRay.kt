package dev.dylantamayo.car.core

/** Pinhole intrinsics of the image the viewer sees, in pixels of a [w] x [h] image. */
data class CameraView(val fx: Double, val fy: Double, val cx: Double, val cy: Double, val w: Int, val h: Int)

/**
 * Taps and goal markers: image <-> the floor, using the ARCore camera pose
 * (camera frame: +x right, +y up, -z forward; world +Y up). [camHeight] is the lens above the floor.
 */
object FloorRay {
    private fun rotate(p: ArPose, x: Double, y: Double, z: Double): DoubleArray {
        val qx = p.qx; val qy = p.qy; val qz = p.qz; val qw = p.qw
        return doubleArrayOf(
            (1 - 2 * (qy * qy + qz * qz)) * x + 2 * (qx * qy - qz * qw) * y + 2 * (qx * qz + qy * qw) * z,
            2 * (qx * qy + qz * qw) * x + (1 - 2 * (qx * qx + qz * qz)) * y + 2 * (qy * qz - qx * qw) * z,
            2 * (qx * qz - qy * qw) * x + 2 * (qy * qz + qx * qw) * y + (1 - 2 * (qx * qx + qy * qy)) * z,
        )
    }

    private fun rotateBack(p: ArPose, x: Double, y: Double, z: Double) = rotate(p.copy(qx = -p.qx, qy = -p.qy, qz = -p.qz), x, y, z)

    /** Where the pixel (u, v), as 0..1 fractions of the image, meets the floor: ARCore world [x, z], or null above the horizon. */
    fun tap(u: Double, v: Double, pose: ArPose, cam: CameraView, camHeight: Double): DoubleArray? {
        val dx = (u * cam.w - cam.cx) / cam.fx
        val dy = -(v * cam.h - cam.cy) / cam.fy
        val d = rotate(pose, dx, dy, -1.0)
        if (d[1] >= -1e-6) return null
        val t = camHeight / -d[1]
        val range = t * Math.hypot(d[0], d[2])
        if (range > 15.0) return null
        return doubleArrayOf(pose.tx + t * d[0], pose.tz + t * d[2])
    }

    /** Where a floor point [wx], [wz] (ARCore world) appears, as 0..1 fractions of the image, or null behind the camera. */
    fun project(wx: Double, wz: Double, pose: ArPose, cam: CameraView, camHeight: Double): DoubleArray? {
        val c = rotateBack(pose, wx - pose.tx, -camHeight, wz - pose.tz)
        if (c[2] >= -1e-3) return null
        val u = (cam.cx + cam.fx * c[0] / -c[2]) / cam.w
        val v = (cam.cy - cam.fy * c[1] / -c[2]) / cam.h
        return doubleArrayOf(u, v)
    }
}
