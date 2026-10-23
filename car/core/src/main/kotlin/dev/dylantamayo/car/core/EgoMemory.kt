package dev.dylantamayo.car.core

import kotlin.math.atan2
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

/** Port of envs/memory.py: world-frame obstacle points of the last few seconds, as a sector ring. */
class EgoMemory(private val sectors: Int, private val seconds: Double, private val normMax: Double, private val width: Int) {
    private val sectorRad = 2.0 * Math.PI / sectors
    private var rows = 1
    private var x = DoubleArray(width)
    private var y = DoubleArray(width)
    private var stamp = DoubleArray(width) { Double.NEGATIVE_INFINITY }
    private var row = 0

    fun reset(dt: Double) {
        rows = ceil(seconds / dt).toInt() + 1
        x = DoubleArray(rows * width)
        y = DoubleArray(rows * width)
        stamp = DoubleArray(rows * width) { Double.NEGATIVE_INFINITY }
        row = 0
    }

    fun clear() = stamp.fill(Double.NEGATIVE_INFINITY)

    /** Once per step; empty arrays when nothing is new. */
    fun insert(px: DoubleArray, py: DoubleArray, stamps: DoubleArray) {
        val r = row
        row = (row + 1) % rows
        val base = r * width
        for (k in 0 until width) stamp[base + k] = Double.NEGATIVE_INFINITY
        for (k in px.indices) {
            x[base + k] = px[k]
            y[base + k] = py[k]
            stamp[base + k] = stamps[k]
        }
    }

    fun ring(px: Double, py: Double, theta: Double, now: Double): FloatArray {
        val out = FloatArray(2 * sectors) { 1f }
        val c = cos(theta)
        val s = sin(theta)
        val bestKey = DoubleArray(sectors) { Double.POSITIVE_INFINITY }
        val bestDist = DoubleArray(sectors)
        val bestStamp = DoubleArray(sectors)
        for (k in stamp.indices) {
            if (stamp[k] < now - seconds) continue
            val dx = x[k] - px
            val dy = y[k] - py
            val fwd = c * dx + s * dy
            val left = c * dy - s * dx
            val dist = hypot(fwd, left)
            if (dist >= normMax) continue
            val sector = (atan2(left, fwd) / sectorRad + (sectors + 0.5)).toLong().mod(sectors)
            val key = sector + dist / normMax
            if (key < bestKey[sector]) {
                bestKey[sector] = key
                bestDist[sector] = dist
                bestStamp[sector] = stamp[k]
            }
        }
        for (i in 0 until sectors) {
            if (bestKey[i] == Double.POSITIVE_INFINITY) continue
            out[i] = (bestDist[i] / normMax * 2.0 - 1.0).toFloat()
            out[sectors + i] = (minOf((now - bestStamp[i]) / seconds, 1.0) * 2.0 - 1.0).toFloat()
        }
        return out
    }
}
