package dev.dylantamayo.car.app

import android.content.Context
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.os.SystemClock
import android.util.Log
import com.google.ar.core.ArCoreApk
import com.google.ar.core.CameraConfig
import com.google.ar.core.CameraConfigFilter
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import com.google.ar.core.exceptions.NotYetAvailableException
import dev.dylantamayo.car.core.ArPose
import dev.dylantamayo.car.core.Buckets
import dev.dylantamayo.car.core.DepthBucketizer
import dev.dylantamayo.car.core.DepthParams
import dev.dylantamayo.car.core.RawDepth
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/** What the HUD shows: one immutable snapshot per depth frame. */
class DepthSnapshot(
    val buckets: Buckets,
    val pose: ArPose,
    val stampNs: Long,
    val clockOffsetMs: Double,
    val depthW: Int, val depthH: Int,
    val fovDeg: Double,
    val validPixels: Int,
)

class ArStatus(val tracking: String, val pauseReason: String, val frames: Int, val depthFrames: Int, val cpuSize: String, val msg: String)

/** Owns the ARCore session and its GL thread (docs/phone-app-plan.md 7.1-7.4). */
class ArRunner(
    private val context: Context, camHeight: Double,
    hMinBase: Double = 0.04, hMinPerM: Double = 0.03, confMin: Int = 128,
) : GLSurfaceView.Renderer {
    private var session: Session? = null
    private var texture = 0
    private var viewW = 0
    private var viewH = 0
    private var geometryDirty = true
    private var frames = 0
    private var depthFrames = 0
    private var lastDepthStamp = 0L
    private var cpuSize = "?"
    private var offsets = ArrayList<Double>()
    @Volatile private var clockOffsetMs = Double.NaN
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "depth").apply { priority = Thread.NORM_PRIORITY } }
    private val busy = java.util.concurrent.atomic.AtomicBoolean(false)
    @Volatile var params = DepthParams(camHeight = camHeight, hMinBase = hMinBase, hMinPerM = hMinPerM, confMin = confMin)
    private val bucketizer = DepthBucketizer(params)

    val snapshot = AtomicReference<DepthSnapshot?>(null)
    val status = AtomicReference(ArStatus("-", "-", 0, 0, "?", "starting"))
    @Volatile var latestPose: ArPose? = null

    /** A pose and the (epoch µs) moment its camera frame was captured, so a tap can be matched to the frame it was made on. */
    class PoseAt(val us: Long, val pose: ArPose)
    val poseHistory = java.util.concurrent.ConcurrentLinkedDeque<PoseAt>()
    /** Intrinsics of the CPU camera image (the video the browser sees). */
    @Volatile var cameraView: dev.dylantamayo.car.core.CameraView? = null
    /** Receives each camera image as NV12 with its capture time (epoch µs). Called on the GL thread: hand off quickly. */
    @Volatile var frameSink: ((ByteArray, Int, Int, Long) -> Unit)? = null
    @Volatile var videoEvery = 2

    private fun epochUs(stampNs: Long) = System.currentTimeMillis() * 1000L - (SystemClock.elapsedRealtimeNanos() - stampNs) / 1000L

    fun poseAt(us: Long): ArPose? {
        var best: PoseAt? = null
        for (p in poseHistory) if (best == null || Math.abs(p.us - us) < Math.abs(best.us - us)) best = p
        return best?.pose ?: latestPose
    }

    private fun nv12(img: android.media.Image): ByteArray {
        val w = img.width; val h = img.height
        val out = ByteArray(w * h * 3 / 2)
        // Plane.getBuffer() may hand back a fresh buffer on every call, so take each one once.
        val y = img.planes[0]; val yb = y.buffer
        for (r in 0 until h) { yb.position(r * y.rowStride); yb.get(out, r * w, w) }
        val u = img.planes[1]; val v = img.planes[2]
        val ub = u.buffer; val vb = v.buffer
        var o = w * h
        if (u.pixelStride == 2 && v.pixelStride == 2) {
            // The usual layout: the U plane is already U V U V ..., so a row is one bulk copy.
            for (r in 0 until h / 2) {
                val start = r * u.rowStride
                ub.position(start)
                ub.get(out, o, minOf(w, ub.limit() - start))
                o += w
            }
            return out
        }
        for (r in 0 until h / 2) {
            for (c in 0 until w / 2) {
                out[o++] = ub.get(r * u.rowStride + c * u.pixelStride)
                out[o++] = vb.get(r * v.rowStride + c * v.pixelStride)
            }
        }
        return out
    }

    private fun say(msg: String) {
        val s = status.get()
        status.set(ArStatus(s.tracking, s.pauseReason, frames, depthFrames, cpuSize, msg))
        Log.i(TAG, msg)
    }

    /** Must run on the UI thread; returns false when ARCore still needs installing. */
    fun open(activity: android.app.Activity): Boolean {
        if (session != null) return true
        when (ArCoreApk.getInstance().requestInstall(activity, true)) {
            ArCoreApk.InstallStatus.INSTALL_REQUESTED -> return false
            ArCoreApk.InstallStatus.INSTALLED -> {}
        }
        val s = Session(context)
        val filter = CameraConfigFilter(s)
            .setTargetFps(java.util.EnumSet.of(CameraConfig.TargetFps.TARGET_FPS_30))
            .setDepthSensorUsage(java.util.EnumSet.of(CameraConfig.DepthSensorUsage.DO_NOT_USE))
        val configs = s.getSupportedCameraConfigs(filter)
        val best = configs.minByOrNull {
            val d = it.imageSize
            Math.abs(d.width * d.height - 1280 * 720)
        }
        if (best != null) {
            s.cameraConfig = best
            cpuSize = "${best.imageSize.width}x${best.imageSize.height}"
        }
        Log.i(TAG, "camera configs: " + configs.joinToString { "${it.imageSize}@${it.facingDirection}" } + " chose $cpuSize")
        val cfg = Config(s)
        cfg.depthMode = if (s.isDepthModeSupported(Config.DepthMode.AUTOMATIC)) Config.DepthMode.AUTOMATIC else Config.DepthMode.DISABLED
        cfg.focusMode = Config.FocusMode.FIXED
        cfg.updateMode = Config.UpdateMode.LATEST_CAMERA_IMAGE
        cfg.planeFindingMode = Config.PlaneFindingMode.DISABLED
        cfg.lightEstimationMode = Config.LightEstimationMode.DISABLED
        cfg.instantPlacementMode = Config.InstantPlacementMode.DISABLED
        s.configure(cfg)
        Log.i(TAG, "depth mode ${cfg.depthMode}")
        session = s
        return true
    }

    fun resume() { session?.resume() }
    fun pause() { session?.pause() }
    fun close() { session?.close(); session = null; worker.shutdown() }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        val t = IntArray(1)
        GLES20.glGenTextures(1, t, 0)
        texture = t[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texture)
        session?.setCameraTextureName(texture)
        GLES20.glClearColor(0f, 0f, 0f, 1f)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = width; viewH = height; geometryDirty = true
        GLES20.glViewport(0, 0, width, height)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT)
        val s = session ?: return
        if (geometryDirty && viewW > 0) {
            s.setDisplayGeometry(android.view.Surface.ROTATION_90, viewW, viewH)
            geometryDirty = false
        }
        val frame: Frame = try { s.update() } catch (e: Exception) { say("update failed: $e"); return }
        frames++
        val cam = frame.camera
        val ts = cam.trackingState
        status.set(ArStatus(ts.name, cam.trackingFailureReason.name, frames, depthFrames, cpuSize, status.get().msg))
        if (ts != TrackingState.TRACKING) { latestPose = latestPose?.copy(tracking = false); return }
        val p = cam.pose
        val q = p.rotationQuaternion
        val pose = ArPose(p.tx().toDouble(), p.ty().toDouble(), p.tz().toDouble(), q[0].toDouble(), q[1].toDouble(), q[2].toDouble(), q[3].toDouble())
        latestPose = pose
        val stamp = frame.timestamp
        val us = epochUs(stamp)
        poseHistory.addLast(PoseAt(us, pose))
        while (poseHistory.size > 90) poseHistory.pollFirst()
        cam.imageIntrinsics.let { k ->
            cameraView = dev.dylantamayo.car.core.CameraView(
                k.focalLength[0].toDouble(), k.focalLength[1].toDouble(), k.principalPoint[0].toDouble(), k.principalPoint[1].toDouble(),
                k.imageDimensions[0], k.imageDimensions[1],
            )
        }
        val sink = frameSink
        if (sink != null && frames % videoEvery == 0) {
            try {
                frame.acquireCameraImage().use { img -> sink(nv12(img), img.width, img.height, us) }
            } catch (e: NotYetAvailableException) { } catch (e: Exception) { say("camera image: $e") }
        }
        if (offsets.size < 100) {
            offsets.add((SystemClock.elapsedRealtimeNanos() - stamp) / 1e6)
            if (offsets.size == 100) {
                val sorted = offsets.sorted()
                clockOffsetMs = sorted[50]
                say("frame timestamp lag ms: min %.1f median %.1f max %.1f".format(sorted.first(), clockOffsetMs, sorted.last()))
            }
        }
        if (frames % 60 == 0) {
            // Diagnostic: the smoothed depth image, which may exist when the raw one is empty.
            try {
                frame.acquireDepthImage16Bits().use { d ->
                    val b = d.planes[0].buffer.order(java.nio.ByteOrder.nativeOrder()).asShortBuffer()
                    var n = 0; var mn = 65535; var mx = 0
                    while (b.hasRemaining()) { val v = b.get().toInt() and 0xFFFF; if (v != 0) { n++; mn = minOf(mn, v); mx = maxOf(mx, v) } }
                    Log.i(TAG, "smoothed depth ${d.width}x${d.height} nonzero=$n min=$mn max=$mx mm")
                }
            } catch (e: NotYetAvailableException) { Log.i(TAG, "smoothed depth not yet available") }
        }
        if (stamp == lastDepthStamp) return
        val depth = try { frame.acquireRawDepthImage16Bits() } catch (e: NotYetAvailableException) { return } catch (e: Exception) { say("depth: $e"); return }
        val conf = try { frame.acquireRawDepthConfidenceImage() } catch (e: Exception) { null }
        try {
            if (!busy.compareAndSet(false, true)) return  // drop: the worker is behind
            val w = depth.width; val h = depth.height
            val dBuf = depth.planes[0].buffer.order(java.nio.ByteOrder.nativeOrder()).asShortBuffer()
            val mm = ShortArray(w * h).also { dBuf.get(it) }
            val cBytes = conf?.let { c ->
                val b = c.planes[0].buffer
                ByteArray(w * h).also { out ->
                    // The confidence plane may have a row stride wider than the width.
                    val rs = c.planes[0].rowStride
                    for (r in 0 until minOf(h, c.height)) { b.position(r * rs); b.get(out, r * w, minOf(w, c.width)) }
                }
            }
            val k = cam.imageIntrinsics
            val fl = k.focalLength; val pp = k.principalPoint; val dim = k.imageDimensions
            val sx = w.toDouble() / dim[0]; val sy = h.toDouble() / dim[1]
            val raw = RawDepth(w, h, mm, cBytes, fl[0] * sx, fl[1] * sy, pp[0] * sx, pp[1] * sy, pose, stamp)
            lastDepthStamp = stamp
            depthFrames++
            val offset = clockOffsetMs
            worker.execute {
                try {
                    if (depthFrames % 30 == 0 && mm.count { it.toInt() != 0 } > 3000) dump(raw)
                    val b = bucketizer.process(raw)
                    val valid = mm.count { (it.toInt() and 0xFFFF) != 0 }
                    val fov = Math.toDegrees(2 * Math.atan(dim[0] / (2.0 * fl[0])))
                    snapshot.set(DepthSnapshot(b, pose, stamp, offset, w, h, fov, valid))
                } finally { busy.set(false) }
            }
        } finally {
            depth.close(); conf?.close()
        }
    }

    /** Debug: the latest raw depth image and its pose, for offline analysis (adb run-as ... cat files/depth.json). */
    private fun dump(d: RawDepth) {
        val sb = StringBuilder("{\"w\":${d.w},\"h\":${d.h},\"fx\":${d.fx},\"fy\":${d.fy},\"cx\":${d.cx},\"cy\":${d.cy},")
        sb.append("\"pose\":[${d.pose.tx},${d.pose.ty},${d.pose.tz},${d.pose.qx},${d.pose.qy},${d.pose.qz},${d.pose.qw}],")
        sb.append("\"depth\":[").append(d.depthMm.joinToString(",") { (it.toInt() and 0xFFFF).toString() }).append("],")
        sb.append("\"conf\":[").append((d.confidence ?: ByteArray(0)).joinToString(",") { (it.toInt() and 0xFF).toString() }).append("]}")
        java.io.File(context.filesDir, "depth.json").writeText(sb.toString())
    }

    companion object { const val TAG = "CarAr" }
}
