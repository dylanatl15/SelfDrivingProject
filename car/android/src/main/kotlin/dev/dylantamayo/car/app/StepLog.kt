package dev.dylantamayo.car.app

import android.util.Log
import dev.dylantamayo.car.core.Json
import java.io.File
import java.util.concurrent.LinkedBlockingQueue
import java.util.zip.GZIPOutputStream

/**
 * One gzipped JSON line per control step (plan 7.13), in the field names of `selfdrive.link.golden`
 * plus the mode, the sender and step timings, so `selfdrive.link.phone_replay` can replay it.
 * Rows go through a queue to a writer thread; the control thread never waits on the disk.
 */
class StepLog(private val dir: File, private val header: Map<String, Any?>, private val keepBytes: Long = 300L shl 20) {
    private val queue = LinkedBlockingQueue<String>(4000)
    private val writer = Thread(::drain, "steplog").apply { isDaemon = true }
    @Volatile private var open = true
    val file: File

    init {
        dir.mkdirs()
        prune()
        file = File(dir, "steps-${System.currentTimeMillis()}.jsonl.gz")
        writer.start()
    }

    fun add(row: Map<String, Any?>) {
        if (!open) return
        val line = try { Json.stringify(row) } catch (e: Exception) { return }  // a non-finite number: skip the row
        queue.offer(line)  // full: the disk is behind, drop
    }

    fun close() {
        open = false
        writer.interrupt()
        writer.join(2000)
    }

    private fun drain() {
        try {
            GZIPOutputStream(file.outputStream().buffered(), 1 shl 16, true).use { out ->
                out.write((Json.stringify(header) + "\n").toByteArray())
                var since = 0
                while (open || queue.isNotEmpty()) {
                    val line = try { queue.poll(500, java.util.concurrent.TimeUnit.MILLISECONDS) } catch (e: InterruptedException) { null }
                    if (line != null) { out.write((line + "\n").toByteArray()); since++ }
                    if (since >= 30 || (line == null && since > 0)) { out.flush(); since = 0 }
                }
            }
        } catch (e: Exception) {
            Log.e("StepLog", "writer failed", e)
        }
    }

    /** Delete the oldest logs until the folder fits the budget. */
    private fun prune() {
        val files = dir.listFiles { f -> f.name.startsWith("steps-") }?.sortedBy { it.name } ?: return
        var total = files.sumOf { it.length() }
        for (f in files) { if (total <= keepBytes) break; total -= f.length(); f.delete() }
    }

    companion object { fun list(dir: File): List<File> = dir.listFiles { f -> f.name.startsWith("steps-") }?.sortedBy { it.name } ?: emptyList() }
}
