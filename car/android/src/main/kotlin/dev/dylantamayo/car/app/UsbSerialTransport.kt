package dev.dylantamayo.car.app

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbManager
import android.util.Log
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import com.hoho.android.usbserial.util.SerialInputOutputManager
import dev.dylantamayo.car.core.CarTransport
import dev.dylantamayo.car.core.LineAssembler
import dev.dylantamayo.car.core.Protocol

/**
 * The USB-C link to the ESP32's CP210x bridge, 115200 8N1 (docs/phone-app-plan.md 7.5).
 * DTR and RTS are held low after opening: on these boards they drive EN and IO0 and would reset the ESP32.
 */
class UsbSerialTransport(private val context: Context) : CarTransport {
    private val manager = context.getSystemService(Context.USB_SERVICE) as UsbManager
    private var port: UsbSerialPort? = null
    private var io: SerialInputOutputManager? = null
    private var listener: ((String) -> Unit)? = null
    private val assembler = LineAssembler()
    @Volatile override var connected = false; private set
    @Volatile private var rxBytes = 0L
    @Volatile private var txBytes = 0L
    private var lastStat = 0L
    private var lastRetry = 0L

    private val receiver = object : BroadcastReceiver() {
        override fun onReceive(c: Context, i: Intent) {
            when (i.action) {
                ACTION_PERMISSION -> if (i.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)) open()
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> connect()
                UsbManager.ACTION_USB_DEVICE_DETACHED -> closePort()
            }
        }
    }

    init {
        val f = IntentFilter(ACTION_PERMISSION).apply {
            addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED); addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
        }
        context.registerReceiver(receiver, f, Context.RECEIVER_EXPORTED)
        connect()
    }

    override fun setListener(onLine: (String) -> Unit) { listener = onLine }

    /** Find a device and ask for permission if we do not have it. */
    fun connect() {
        if (connected) return
        val driver = UsbSerialProber.getDefaultProber().findAllDrivers(manager).firstOrNull() ?: return
        val dev: UsbDevice = driver.device
        if (manager.hasPermission(dev)) open() else {
            val pi = PendingIntent.getBroadcast(context, 0, Intent(ACTION_PERMISSION).setPackage(context.packageName), PendingIntent.FLAG_MUTABLE)
            manager.requestPermission(dev, pi)
        }
    }

    private fun open() {
        if (connected) return
        val driver = UsbSerialProber.getDefaultProber().findAllDrivers(manager).firstOrNull() ?: return
        val conn = manager.openDevice(driver.device) ?: return
        val p = driver.ports[0]
        try {
            p.open(conn)
            p.setParameters(Protocol.BAUD, 8, UsbSerialPort.STOPBITS_1, UsbSerialPort.PARITY_NONE)
            p.dtr = false; p.rts = false
        } catch (e: Exception) { Log.e(TAG, "open failed", e); return }
        port = p
        io = SerialInputOutputManager(p, object : SerialInputOutputManager.Listener {
            override fun onNewData(data: ByteArray) {
                rxBytes += data.size
                assembler.feed(data, data.size) { listener?.invoke(it) }
            }
            override fun onRunError(e: Exception) { Log.w(TAG, "serial error", e); closePort() }
        }).also { it.start() }
        connected = true
        Log.i(TAG, "opened ${driver.device.deviceName} ${driver.javaClass.simpleName}")
    }

    override fun write(line: String) {
        val p = port ?: run {
            // A read/write error closes the port without a detach event, so nothing else would reopen it.
            val now = System.currentTimeMillis()
            if (now - lastRetry > 1000) { lastRetry = now; connect() }
            return
        }
        try {
            val b = line.toByteArray(Charsets.US_ASCII)
            p.write(b, 20); txBytes += b.size
            val now = System.currentTimeMillis()
            if (now - lastStat > 2000) { lastStat = now; Log.i(TAG, "tx=$txBytes rx=$rxBytes last='${line.trim()}'") }
        } catch (e: Exception) { Log.w(TAG, "write failed", e); closePort() }
    }

    private fun closePort() {
        connected = false
        io?.stop(); io = null
        try { port?.close() } catch (_: Exception) {}
        port = null
    }

    override fun close() {
        try { context.unregisterReceiver(receiver) } catch (_: Exception) {}
        closePort()
    }

    companion object {
        const val TAG = "CarUsb"
        const val ACTION_PERMISSION = "dev.dylantamayo.car.USB_PERMISSION"
    }
}
