package dev.dylantamayo.car.app

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import dev.dylantamayo.car.core.CoreInfo

class MainActivity : Activity() {
    private lateinit var gl: GLSurfaceView
    private lateinit var hud: TextView
    private var runner: ArRunner? = null
    private val ui = Handler(Looper.getMainLooper())
    private var lastLog = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val prefs = getSharedPreferences("car", MODE_PRIVATE)
        if (intent.hasExtra("cam_height")) prefs.edit().putFloat("cam_height", intent.getFloatExtra("cam_height", 0.12f)).apply()
        val camHeight = prefs.getFloat("cam_height", 0.12f).toDouble()
        val r = ArRunner(this, camHeight)
        runner = r
        gl = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setRenderer(r)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        hud = TextView(this).apply {
            typeface = Typeface.MONOSPACE; textSize = 13f; setTextColor(0xFF66FF66.toInt()); setBackgroundColor(0x88000000.toInt())
            setPadding(16, 8, 16, 8)
        }
        setContentView(FrameLayout(this).apply { addView(gl); addView(hud) })
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
        }
    }

    override fun onResume() {
        super.onResume()
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return
        try {
            if (runner?.open(this) == true) { runner?.resume(); gl.onResume() }
        } catch (e: Exception) {
            Log.e("CarAr", "open failed", e); hud.text = "AR failed: $e"
        }
        ui.post(tick)
    }

    override fun onPause() {
        ui.removeCallbacks(tick)
        gl.onPause()
        runner?.pause()
        super.onPause()
    }

    override fun onDestroy() { runner?.close(); super.onDestroy() }

    override fun onRequestPermissionsResult(code: Int, perms: Array<out String>, results: IntArray) {
        if (results.firstOrNull() == PackageManager.PERMISSION_GRANTED) recreate()
    }

    private val tick = object : Runnable {
        override fun run() {
            val r = runner ?: return
            val st = r.status.get()
            val s = r.snapshot.get()
            val sb = StringBuilder("car ${CoreInfo.VERSION}  ${st.tracking} (${st.pauseReason})  frames ${st.frames} depth ${st.depthFrames}  cpu ${st.cpuSize}\n")
            if (s != null) {
                val b = s.buckets
                sb.append("depth ${s.depthW}x${s.depthH} fov %.1f  valid %d  lag %.0f ms  camH %.2f\n".format(s.fovDeg, s.validPixels, s.clockOffsetMs, r.params.camHeight))
                sb.append("bucket(L->R)  ")
                for (k in 7 downTo 0) sb.append("%5.2f%s ".format(b.ranges[k], if (b.fresh[k]) "*" else " "))
                sb.append("\npixels        ")
                for (k in 7 downTo 0) sb.append("%5d  ".format(b.counts[k]))
                val p = s.pose
                val th = p.floorPose(0.0).third
                sb.append("\npose %.2f %.2f %.2f  heading %.0f deg".format(p.tx, p.ty, p.tz, Math.toDegrees(th)))
                val now = System.currentTimeMillis()
                if (now - lastLog > 1000) {
                    lastLog = now
                    Log.i("CarDepth", "ranges=" + (0..7).joinToString(",") { "%.2f".format(b.ranges[it]) } +
                        " fresh=" + (0..7).joinToString("") { if (b.fresh[it]) "1" else "0" } +
                        " counts=" + b.counts.joinToString(",") + " fov=%.1f valid=%d lag=%.1f".format(s.fovDeg, s.validPixels, s.clockOffsetMs))
                }
            }
            sb.append("\n").append(st.msg)
            hud.text = sb
            ui.postDelayed(this, 100)
        }
    }
}
