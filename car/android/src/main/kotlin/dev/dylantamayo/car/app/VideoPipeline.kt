package dev.dylantamayo.car.app

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.util.Log
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.Executors

/**
 * Camera frames in, carlink video frames out (docs/carlink.md): H.264 for HTTPS viewers, JPEG for
 * plain-HTTP ones. Each format only runs while somebody wants it. Frames are dropped, never queued.
 */
class VideoPipeline(
    private val emit: (ByteArray) -> Unit,
    private val wantH264: () -> Boolean,
    private val wantJpeg: () -> Boolean,
    private val bitrate: Int = 1_500_000,
    private val jpegEvery: Int = 3,
    private val jpegQuality: Int = 60,
) {
    private val worker = Executors.newSingleThreadExecutor { Thread(it, "video").apply { priority = Thread.NORM_PRIORITY - 1 } }
    private val busy = java.util.concurrent.atomic.AtomicBoolean(false)
    private var codec: MediaCodec? = null
    private var drain: Thread? = null
    private var w = 0
    private var h = 0
    private var n = 0
    @Volatile private var wantKey = false

    /** Asks the encoder for a sync frame (a new viewer joined, or a send queue overflowed). */
    fun requestKeyframe() { wantKey = true }

    /** Called with every NV12 camera image; returns at once. */
    fun offer(nv12: ByteArray, width: Int, height: Int, captureUs: Long) {
        val h264 = wantH264(); val jpeg = wantJpeg()
        if (!h264 && !jpeg) { if (codec != null) worker.execute { stop() }; return }
        if (!busy.compareAndSet(false, true)) return
        val c = n++
        worker.execute {
            try {
                if (h264) encode(nv12, width, height, captureUs) else if (codec != null) stop()
                if (jpeg && c % jpegEvery == 0) jpegOut(nv12, width, height, captureUs)
            } catch (e: Exception) {
                Log.e(TAG, "video: $e"); stop()
            } finally { busy.set(false) }
        }
    }

    fun close() { worker.execute { stop() }; worker.shutdown() }

    private fun frame(kind: Int, us: Long, payload: ByteArray, off: Int = 0, len: Int = payload.size): ByteArray {
        val out = ByteArray(9 + len)
        out[0] = kind.toByte()
        for (i in 0 until 8) out[1 + i] = (us shr (56 - 8 * i)).toByte()
        System.arraycopy(payload, off, out, 9, len)
        return out
    }

    private fun jpegOut(nv12: ByteArray, width: Int, height: Int, us: Long) {
        // YuvImage wants NV21 (V first); NV12 is U first.
        val nv21 = nv12.copyOf()
        var i = width * height
        while (i + 1 < nv21.size) { val t = nv21[i]; nv21[i] = nv21[i + 1]; nv21[i + 1] = t; i += 2 }
        val bos = ByteArrayOutputStream(width * height / 8)
        YuvImage(nv21, ImageFormat.NV21, width, height, null).compressToJpeg(Rect(0, 0, width, height), jpegQuality, bos)
        emit(frame(4, us, bos.toByteArray()))
    }

    private fun start(width: Int, height: Int) {
        val fmt = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420SemiPlanar)
            setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            setInteger(MediaFormat.KEY_FRAME_RATE, 30)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 2)
            setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
            setInteger(MediaFormat.KEY_PROFILE, MediaCodecInfo.CodecProfileLevel.AVCProfileBaseline)
            setInteger(MediaFormat.KEY_BITRATE_MODE, MediaCodecInfo.EncoderCapabilities.BITRATE_MODE_CBR)
            setInteger(MediaFormat.KEY_LATENCY, 1)
        }
        val c = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        c.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        c.start()
        codec = c; w = width; h = height; wantKey = true
        drain = Thread({ drainLoop(c) }, "video-drain").also { it.start() }
    }

    private fun stop() {
        val c = codec ?: return
        codec = null
        try { c.stop() } catch (e: Exception) { }
        try { c.release() } catch (e: Exception) { }
        drain?.interrupt(); drain = null
    }

    private fun encode(nv12: ByteArray, width: Int, height: Int, us: Long) {
        if (codec != null && (w != width || h != height)) stop()
        if (codec == null) start(width, height)
        val c = codec ?: return
        if (wantKey) {
            wantKey = false
            c.setParameters(android.os.Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })
        }
        val i = c.dequeueInputBuffer(0)
        if (i < 0) return
        val buf = c.getInputBuffer(i)!!
        buf.clear(); buf.put(nv12)
        c.queueInputBuffer(i, 0, nv12.size, us, 0)
    }

    private fun drainLoop(c: MediaCodec) {
        val info = MediaCodec.BufferInfo()
        var config: ByteArray? = null
        try {
            while (codec === c) {
                val i = c.dequeueOutputBuffer(info, 100_000)
                if (i < 0) continue
                val buf: ByteBuffer = c.getOutputBuffer(i)!!
                val bytes = ByteArray(info.size).also { buf.position(info.offset); buf.get(it) }
                c.releaseOutputBuffer(i, false)
                when {
                    info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0 -> { config = bytes; emit(frame(1, info.presentationTimeUs, bytes)) }
                    info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0 -> {
                        config?.let { emit(frame(1, info.presentationTimeUs, it)) }
                        emit(frame(2, info.presentationTimeUs, bytes))
                    }
                    else -> emit(frame(3, info.presentationTimeUs, bytes))
                }
            }
        } catch (e: Exception) {
            if (codec === c) Log.e(TAG, "drain: $e")
        }
    }

    companion object { const val TAG = "CarVideo" }
}
