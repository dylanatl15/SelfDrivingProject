package dev.dylantamayo.car.app

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Typeface
import android.opengl.GLSurfaceView
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.TextView
import android.view.InputDevice
import android.view.KeyEvent
import android.view.MotionEvent
import android.widget.Button
import dev.dylantamayo.car.core.Request
import dev.dylantamayo.car.core.CarTransport
import dev.dylantamayo.car.core.CoreInfo
import dev.dylantamayo.car.core.ModelBundle
import dev.dylantamayo.car.core.OnnxPolicy
import dev.dylantamayo.car.core.PadState
import dev.dylantamayo.car.core.SimEsp32Transport

class MainActivity : Activity() {
    private lateinit var gl: GLSurfaceView
    private lateinit var hud: TextView
    private var runner: ArRunner? = null
    private val ui = Handler(Looper.getMainLooper())
    private var lastLog = 0L
    private var control: ControlLoop? = null
    private var net: PhoneNet? = null
    private var transport: CarTransport? = null
    private var simThread: Thread? = null
    private var rawInput = ""
    private var pad = PadState()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val prefs = getSharedPreferences("car", MODE_PRIVATE)
        if (intent.hasExtra("cam_height")) prefs.edit().putFloat("cam_height", intent.getFloatExtra("cam_height", 0.12f)).apply()
        val camHeight = prefs.getFloat("cam_height", 0.12f).toDouble()
        // Depth tunables, set once with `--ef h_min_base 0.02 --ef h_min_per_m 0.02 --ei conf_min 100` and kept.
        prefs.edit().apply {
            if (intent.hasExtra("h_min_base")) putFloat("h_min_base", intent.getFloatExtra("h_min_base", 0.04f))
            if (intent.hasExtra("h_min_per_m")) putFloat("h_min_per_m", intent.getFloatExtra("h_min_per_m", 0.03f))
            if (intent.hasExtra("conf_min")) putInt("conf_min", intent.getIntExtra("conf_min", 128))
        }.apply()
        val r = ArRunner(
            this, camHeight, prefs.getFloat("h_min_base", 0.04f).toDouble(),
            prefs.getFloat("h_min_per_m", 0.03f).toDouble(), prefs.getInt("conf_min", 128),
        )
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
        val stop = Button(this).apply {
            text = "STOP"; textSize = 22f; setBackgroundColor(0xCCCC0000.toInt()); setTextColor(0xFFFFFFFF.toInt())
            setOnClickListener { control?.requests?.add(Request.Stop) }
        }
        setContentView(FrameLayout(this).apply {
            addView(gl); addView(hud)
            addView(stop, FrameLayout.LayoutParams(360, 200, android.view.Gravity.BOTTOM or android.view.Gravity.END))
        })
        startControl(prefs)
        if (applicationInfo.flags and android.content.pm.ApplicationInfo.FLAG_DEBUGGABLE != 0) {
            // adb shell am broadcast -a dev.dylantamayo.car.DEBUG --es cmd auto: bench control of the modes.
            registerReceiver(object : android.content.BroadcastReceiver() {
                override fun onReceive(c: android.content.Context, i: Intent) {
                    val q = control?.requests ?: return
                    when (i.getStringExtra("cmd")) {
                        "stop" -> q.add(Request.Stop)
                        "manual" -> q.add(Request.WebManual)
                        "auto" -> q.add(Request.WebAuto)
                        "beat" -> q.add(Request.WebHeartbeat)
                        "clear" -> q.add(Request.ClearGoals)
                        "goal" -> q.add(Request.Goal(i.getFloatExtra("x", 3f).toDouble(), i.getFloatExtra("y", 0f).toDouble()))
                        "hub" -> net?.configureHub(i.getStringExtra("url") ?: "", i.getStringExtra("token") ?: "")
                        "adduser" -> try {
                            net?.addUser(i.getStringExtra("name") ?: return, i.getStringExtra("pass") ?: return)
                        } catch (e: IllegalArgumentException) { Log.e("CarApp", "adduser: ${e.message}") }
                        "drive" -> q.add(Request.Drive(i.getFloatExtra("steer", 0f).toDouble(), i.getFloatExtra("thr", 0f).toDouble()))
                    }
                }
            }, android.content.IntentFilter("dev.dylantamayo.car.DEBUG"), RECEIVER_EXPORTED)
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 1)
        }
    }

    private var stepLog: StepLog? = null

    private fun startControl(prefs: android.content.SharedPreferences) {
        if (intent.hasExtra("transport")) prefs.edit().putString("transport", intent.getStringExtra("transport")).apply()
        val bundleText = assets.open("models/waypoint_s2_patience.json").bufferedReader().readText()
        val bundle = ModelBundle.parse(bundleText)
        stepLog = StepLog(java.io.File(filesDir, "logs"), mapOf(
            "bundle" to dev.dylantamayo.car.core.Json.parse(bundleText), "model" to "waypoint_s2_patience",
            "app" to "car", "started" to System.currentTimeMillis(),
        ))
        val policy = OnnxPolicy(assets.open("models/waypoint_s2_patience.onnx").readBytes())
        val t: CarTransport = if (prefs.getString("transport", "usb") == "sim") {
            SimEsp32Transport().also { sim ->
                simThread = Thread({
                    var next = System.nanoTime()
                    while (!sim.closed) {
                        sim.step(bundle.dt)
                        next += (bundle.dt * 1e9).toLong()
                        val w = next - System.nanoTime()
                        if (w > 0) Thread.sleep(w / 1_000_000, (w % 1_000_000).toInt())
                    }
                }, "sim-esp32").also { it.start() }
            }
        } else UsbSerialTransport(this)
        transport = t
        val c = ControlLoop(bundle, policy, runner!!, t, log = stepLog).also { it.start() }
        control = c
        net = PhoneNet(this, c, runner!!, bundle.depth.mountForward, "waypoint_s2_patience").also { it.start() }
    }

    private fun padNow(): Boolean = InputDevice.getDeviceIds().any {
        val d = InputDevice.getDevice(it); d != null && d.sources and InputDevice.SOURCE_GAMEPAD == InputDevice.SOURCE_GAMEPAD
    }

    private fun push() { control?.pad = pad; control?.padConnected = padNow() }

    override fun onGenericMotionEvent(e: MotionEvent): Boolean {
        if (e.source and InputDevice.SOURCE_JOYSTICK == InputDevice.SOURCE_JOYSTICK && e.action == MotionEvent.ACTION_MOVE) {
            val rt = maxOf(e.getAxisValue(MotionEvent.AXIS_RTRIGGER), e.getAxisValue(MotionEvent.AXIS_GAS)).toDouble()
            val lt = maxOf(e.getAxisValue(MotionEvent.AXIS_LTRIGGER), e.getAxisValue(MotionEvent.AXIS_BRAKE)).toDouble()
            pad = pad.copy(stickX = e.getAxisValue(MotionEvent.AXIS_X).toDouble(), r2 = rt, l2 = lt)
            rawInput = "axes X %.2f Y %.2f Z %.2f RZ %.2f LT %.2f RT %.2f".format(
                e.getAxisValue(MotionEvent.AXIS_X), e.getAxisValue(MotionEvent.AXIS_Y), e.getAxisValue(MotionEvent.AXIS_Z),
                e.getAxisValue(MotionEvent.AXIS_RZ), lt, rt)
            push(); return true
        }
        return super.onGenericMotionEvent(e)
    }

    override fun dispatchKeyEvent(e: KeyEvent): Boolean {
        if (e.source and InputDevice.SOURCE_GAMEPAD == InputDevice.SOURCE_GAMEPAD && e.repeatCount == 0) {
            val down = e.action == KeyEvent.ACTION_DOWN
            rawInput = "key ${KeyEvent.keyCodeToString(e.keyCode)} ${if (down) "down" else "up"}"
            pad = when (e.keyCode) {
                KeyEvent.KEYCODE_BUTTON_A -> pad.copy(cross = down)
                KeyEvent.KEYCODE_BUTTON_B -> pad.copy(circle = down)
                KeyEvent.KEYCODE_BUTTON_Y -> pad.copy(triangle = down)
                KeyEvent.KEYCODE_BUTTON_R1 -> pad.copy(r1 = down)
                KeyEvent.KEYCODE_BUTTON_L1 -> pad.copy(l1 = down)
                KeyEvent.KEYCODE_BUTTON_START -> pad.copy(options = down)
                else -> pad
            }
            push(); return true
        }
        return super.dispatchKeyEvent(e)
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

    override fun onDestroy() {
        control?.running = false; net?.stop(); stepLog?.close(); transport?.close(); runner?.close(); super.onDestroy()
    }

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
                sb.append("depth ${s.depthW}x${s.depthH} fov %.1f  valid %d  lag %.0f ms  camH %.3f  floor cut %.3f+%.3f/m  conf>=%d\n".format(s.fovDeg, s.validPixels, s.clockOffsetMs, r.params.camHeight, r.params.hMinBase, r.params.hMinPerM, r.params.confMin))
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
            control?.state?.get()?.let { c ->
                sb.append("\nMODE ${c.mode} (${c.source}) ${c.reason}  track=${c.tracking} esp=${if (c.espUp) "up" else "SILENT"} pad=${c.padConnected} assist=${c.assist}")
                sb.append("\ncmd steer %.2f thr %.2f did %d  speed %.2f  tel age %.0f ms  badcrc %d  loop %.1f ms".format(c.steer, c.throttle, c.did, c.speed, c.telemetryAge * 1000, c.badCrc, c.loopMs))
                c.proposal?.let { sb.append("\nmodel proposes steer %.2f thr %.2f -> shield %.2f/%.2f".format(it.steer, it.throttle, it.shielded.steer, it.shielded.throttle)) }
                sb.append("\ngoals ${c.goals.size}  $rawInput")
            }
            net?.let { n -> sb.append("\n").append(n.banner).append(if (n.remoteUp) "  [hub up]" else "") }
            sb.append("\n").append(st.msg)
            hud.text = sb
            ui.postDelayed(this, 100)
        }
    }
}
