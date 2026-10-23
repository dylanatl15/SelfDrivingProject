package dev.dylantamayo.car.core

/**
 * A small JSON reader: objects become Map, arrays List, numbers Double, plus String, Boolean
 * and null. The core stays free of dependencies so it runs unchanged on the phone and the hub.
 */
object Json {
    /** Writes Map, List, String, Boolean, null and numbers (whole doubles without a fraction). */
    fun stringify(v: Any?): String = StringBuilder().also { write(it, v) }.toString()

    private fun write(b: StringBuilder, v: Any?) {
        when (v) {
            null -> b.append("null")
            is Boolean -> b.append(v)
            is Int, is Long -> b.append(v)
            is Number -> {
                val d = v.toDouble()
                require(d.isFinite()) { "non-finite number" }
                if (d == Math.rint(d) && Math.abs(d) < 1e15) b.append(d.toLong()) else b.append(d)
            }
            is String -> quote(b, v)
            is Map<*, *> -> {
                b.append('{')
                var first = true
                for ((k, x) in v) {
                    if (!first) b.append(',')
                    first = false
                    quote(b, k as String); b.append(':'); write(b, x)
                }
                b.append('}')
            }
            is Iterable<*> -> {
                b.append('[')
                var first = true
                for (x in v) { if (!first) b.append(','); first = false; write(b, x) }
                b.append(']')
            }
            is DoubleArray -> write(b, v.toList())
            is FloatArray -> write(b, v.map { it.toDouble() })
            is IntArray -> write(b, v.toList())
            is BooleanArray -> write(b, v.toList())
            else -> error("cannot write ${v::class}")
        }
    }

    private fun quote(b: StringBuilder, s: String) {
        b.append('"')
        for (c in s) when {
            c == '"' -> b.append("\\\"")
            c == '\\' -> b.append("\\\\")
            c == '\n' -> b.append("\\n")
            c == '\r' -> b.append("\\r")
            c == '\t' -> b.append("\\t")
            c < ' ' -> b.append(String.format("\\u%04x", c.code))
            else -> b.append(c)
        }
        b.append('"')
    }

    fun parse(text: String): Any? {
        val p = Parser(text)
        val v = p.value()
        p.ws()
        require(p.i == text.length) { "trailing data at ${p.i}" }
        return v
    }

    private class Parser(val s: String) {
        var i = 0

        fun ws() {
            while (i < s.length && s[i].isWhitespace()) i++
        }

        fun value(): Any? {
            ws()
            require(i < s.length) { "unexpected end" }
            return when (val c = s[i]) {
                '{' -> obj()
                '[' -> arr()
                '"' -> str()
                't' -> lit("true", true)
                'f' -> lit("false", false)
                'n' -> lit("null", null)
                else -> if (c == '-' || c.isDigit()) num() else error("bad character '$c' at $i")
            }
        }

        fun lit(word: String, v: Any?): Any? {
            require(s.startsWith(word, i)) { "bad literal at $i" }
            i += word.length
            return v
        }

        fun num(): Double {
            val start = i
            while (i < s.length && (s[i].isDigit() || s[i] in "+-.eE")) i++
            return s.substring(start, i).toDouble()
        }

        fun str(): String {
            i++
            val sb = StringBuilder()
            while (true) {
                require(i < s.length) { "unterminated string" }
                val c = s[i++]
                when (c) {
                    '"' -> return sb.toString()
                    '\\' -> {
                        when (val e = s[i++]) {
                            'n' -> sb.append('\n')
                            't' -> sb.append('\t')
                            'r' -> sb.append('\r')
                            'b' -> sb.append('\b')
                            'f' -> sb.append('\u000c')
                            'u' -> {
                                sb.append(s.substring(i, i + 4).toInt(16).toChar())
                                i += 4
                            }
                            else -> sb.append(e)
                        }
                    }
                    else -> sb.append(c)
                }
            }
        }

        fun arr(): List<Any?> {
            i++
            val out = ArrayList<Any?>()
            ws()
            if (s[i] == ']') { i++; return out }
            while (true) {
                out.add(value())
                ws()
                when (s[i++]) {
                    ',' -> continue
                    ']' -> return out
                    else -> error("expected , or ] at ${i - 1}")
                }
            }
        }

        fun obj(): Map<String, Any?> {
            i++
            val out = LinkedHashMap<String, Any?>()
            ws()
            if (s[i] == '}') { i++; return out }
            while (true) {
                ws()
                val k = str()
                ws()
                require(s[i++] == ':') { "expected : at ${i - 1}" }
                out[k] = value()
                ws()
                when (s[i++]) {
                    ',' -> continue
                    '}' -> return out
                    else -> error("expected , or } at ${i - 1}")
                }
            }
        }
    }
}

@Suppress("UNCHECKED_CAST")
fun Any?.obj(key: String): Map<String, Any?> =
    ((this as Map<String, Any?>)[key] ?: error("missing key '$key'")) as Map<String, Any?>

fun Any?.num(key: String): Double = ((this as Map<*, *>)[key] ?: error("missing key '$key'")) as Double

fun Any?.int(key: String): Int = num(key).toInt()

fun Any?.bool(key: String): Boolean = ((this as Map<*, *>)[key] ?: error("missing key '$key'")) as Boolean

fun Any?.str(key: String): String = ((this as Map<*, *>)[key] ?: error("missing key '$key'")) as String

@Suppress("UNCHECKED_CAST")
fun Any?.list(key: String): List<Any?> = ((this as Map<*, *>)[key] ?: error("missing key '$key'")) as List<Any?>
