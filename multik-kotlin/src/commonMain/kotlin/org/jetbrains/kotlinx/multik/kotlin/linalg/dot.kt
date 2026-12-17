package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.initMemoryView

internal fun <T> dotMatrix(a: MultiArray<T, D2>, b: MultiArray<T, D2>): D2Array<T> {
    requireDotShape(a.shape, b.shape)
    val (n, m) = a.shape
    val p = b.shape[1]
    val x = a.packed()
    val y = b.packed()
    val result = initMemoryView<T>(n * p, a.dtype)
    when (a.dtype) {
        DataType.ByteDataType -> {
            val product = IntArray(n * p)
            matMul(x.getByteArray().toIntArray(), y.getByteArray().toIntArray(), product, n, m, p)
            val bytes = result.getByteArray()
            for (i in bytes.indices) bytes[i] = product[i].toByte()
        }
        DataType.ShortDataType -> {
            val product = IntArray(n * p)
            matMul(x.getShortArray().toIntArray(), y.getShortArray().toIntArray(), product, n, m, p)
            val shorts = result.getShortArray()
            for (i in shorts.indices) shorts[i] = product[i].toShort()
        }
        DataType.IntDataType -> matMul(x.getIntArray(), y.getIntArray(), result.getIntArray(), n, m, p)
        DataType.LongDataType -> matMul(x.getLongArray(), y.getLongArray(), result.getLongArray(), n, m, p)
        DataType.FloatDataType -> matMul(x.getFloatArray(), y.getFloatArray(), result.getFloatArray(), n, m, p)
        DataType.DoubleDataType -> matMul(x.getDoubleArray(), y.getDoubleArray(), result.getDoubleArray(), n, m, p)
        DataType.ComplexFloatDataType ->
            matMulComplex(x.getFloatArray(), y.getFloatArray(), result.getFloatArray(), n, m, p)
        DataType.ComplexDoubleDataType ->
            matMulComplex(x.getDoubleArray(), y.getDoubleArray(), result.getDoubleArray(), n, m, p)
    }
    return D2Array(result, shape = intArrayOf(n, p), dim = D2)
}

internal fun <T> dotMatrixVector(a: MultiArray<T, D2>, b: MultiArray<T, D1>): D1Array<T> {
    requireDotShape(a.shape, b.shape)
    val (n, m) = a.shape
    val (rowStride, colStride) = a.strides
    val bStride = b.strides[0]
    val result = initMemoryView<T>(n, a.dtype)
    when (a.dtype) {
        DataType.ByteDataType -> {
            val x = a.data.getByteArray()
            val y = b.data.getByteArray()
            val out = result.getByteArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m).toByte()
        }
        DataType.ShortDataType -> {
            val x = a.data.getShortArray()
            val y = b.data.getShortArray()
            val out = result.getShortArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m).toShort()
        }
        DataType.IntDataType -> {
            val x = a.data.getIntArray()
            val y = b.data.getIntArray()
            val out = result.getIntArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m)
        }
        DataType.LongDataType -> {
            val x = a.data.getLongArray()
            val y = b.data.getLongArray()
            val out = result.getLongArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m)
        }
        DataType.FloatDataType -> {
            val x = a.data.getFloatArray()
            val y = b.data.getFloatArray()
            val out = result.getFloatArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m)
        }
        DataType.DoubleDataType -> {
            val x = a.data.getDoubleArray()
            val y = b.data.getDoubleArray()
            val out = result.getDoubleArray()
            for (i in 0 until n) out[i] = dot(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m)
        }
        DataType.ComplexFloatDataType -> {
            val x = a.data.getFloatArray()
            val y = b.data.getFloatArray()
            val out = result.getFloatArray()
            for (i in 0 until n) dotComplex(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m, out, i)
        }
        DataType.ComplexDoubleDataType -> {
            val x = a.data.getDoubleArray()
            val y = b.data.getDoubleArray()
            val out = result.getDoubleArray()
            for (i in 0 until n) dotComplex(x, a.offset + i * rowStride, colStride, y, b.offset, bStride, m, out, i)
        }
    }
    return D1Array(result, shape = intArrayOf(n), dim = D1)
}

@Suppress("UNCHECKED_CAST")
internal fun <T> dotVectors(a: MultiArray<T, D1>, b: MultiArray<T, D1>): T {
    val n = a.shape[0]
    require(n == b.shape[0]) { "Vector sizes don't match: $n != ${b.shape[0]}" }
    val s = a.strides[0]
    val t = b.strides[0]
    return when (a.dtype) {
        DataType.ByteDataType -> dot(a.data.getByteArray(), a.offset, s, b.data.getByteArray(), b.offset, t, n).toByte()
        DataType.ShortDataType ->
            dot(a.data.getShortArray(), a.offset, s, b.data.getShortArray(), b.offset, t, n).toShort()
        DataType.IntDataType -> dot(a.data.getIntArray(), a.offset, s, b.data.getIntArray(), b.offset, t, n)
        DataType.LongDataType -> dot(a.data.getLongArray(), a.offset, s, b.data.getLongArray(), b.offset, t, n)
        DataType.FloatDataType -> dot(a.data.getFloatArray(), a.offset, s, b.data.getFloatArray(), b.offset, t, n)
        DataType.DoubleDataType -> dot(a.data.getDoubleArray(), a.offset, s, b.data.getDoubleArray(), b.offset, t, n)
        DataType.ComplexFloatDataType -> FloatArray(2).let {
            dotComplex(a.data.getFloatArray(), a.offset, s, b.data.getFloatArray(), b.offset, t, n, it, 0)
            ComplexFloat(it[0], it[1])
        }
        DataType.ComplexDoubleDataType -> DoubleArray(2).let {
            dotComplex(a.data.getDoubleArray(), a.offset, s, b.data.getDoubleArray(), b.offset, t, n, it, 0)
            ComplexDouble(it[0], it[1])
        }
    } as T
}

private fun ByteArray.toIntArray(): IntArray = IntArray(size) { this[it].toInt() }

private fun ShortArray.toIntArray(): IntArray = IntArray(size) { this[it].toInt() }

/*
 * matMul adds a·b to the zero c for the row-major matrices a (n×m), b (m×p) and c (n×p).
 *
 * A row of c is the sum of the rows of b times the elements of a row of a. It is accumulated over two rows of b at
 * once, in arrays of their own, see `toRows`; short rows are not worth the copying. The floating-point types still
 * add the two products one after the other: their sum may overflow where the sum in order does not.
 */

private fun matMul(a: IntArray, b: IntArray, c: IntArray, n: Int, m: Int, p: Int) {
    if (p < SHORT_ROW) {
        for (i in 0 until n) for (k in 0 until m) {
            val x = a[i * m + k]
            for (j in 0 until p) c[i * p + j] += x * b[k * p + j]
        }
        return
    }
    val rows = Array(m) { b.copyOfRange(it * p, (it + 1) * p) }
    val sum = IntArray(p)
    for (i in 0 until n) {
        sum.fill(0)
        for (k in 0 until m - 1 step 2) {
            val x = a[i * m + k]
            val y = a[i * m + k + 1]
            val u = rows[k]
            val v = rows[k + 1]
            for (j in 0 until p) sum[j] += x * u[j] + y * v[j]
        }
        if (m % 2 == 1) {
            val x = a[i * m + m - 1]
            val u = rows[m - 1]
            for (j in 0 until p) sum[j] += x * u[j]
        }
        sum.copyInto(c, i * p)
    }
}

private fun matMul(a: LongArray, b: LongArray, c: LongArray, n: Int, m: Int, p: Int) {
    if (p < SHORT_ROW) {
        for (i in 0 until n) for (k in 0 until m) {
            val x = a[i * m + k]
            for (j in 0 until p) c[i * p + j] += x * b[k * p + j]
        }
        return
    }
    val rows = Array(m) { b.copyOfRange(it * p, (it + 1) * p) }
    val sum = LongArray(p)
    for (i in 0 until n) {
        sum.fill(0L)
        for (k in 0 until m - 1 step 2) {
            val x = a[i * m + k]
            val y = a[i * m + k + 1]
            val u = rows[k]
            val v = rows[k + 1]
            for (j in 0 until p) sum[j] += x * u[j] + y * v[j]
        }
        if (m % 2 == 1) {
            val x = a[i * m + m - 1]
            val u = rows[m - 1]
            for (j in 0 until p) sum[j] += x * u[j]
        }
        sum.copyInto(c, i * p)
    }
}

private fun matMul(a: FloatArray, b: FloatArray, c: FloatArray, n: Int, m: Int, p: Int) {
    if (p < SHORT_ROW) {
        for (i in 0 until n) for (k in 0 until m) {
            val x = a[i * m + k]
            for (j in 0 until p) c[i * p + j] += x * b[k * p + j]
        }
        return
    }
    val rows = b.toRows(m, p)
    val sum = FloatArray(p)
    for (i in 0 until n) {
        sum.fill(0f)
        for (k in 0 until m - 1 step 2) {
            val x = a[i * m + k]
            val y = a[i * m + k + 1]
            val u = rows[k]
            val v = rows[k + 1]
            for (j in 0 until p) sum[j] = sum[j] + x * u[j] + y * v[j]
        }
        if (m % 2 == 1) {
            val x = a[i * m + m - 1]
            val u = rows[m - 1]
            for (j in 0 until p) sum[j] += x * u[j]
        }
        sum.copyInto(c, i * p)
    }
}

private fun matMul(a: DoubleArray, b: DoubleArray, c: DoubleArray, n: Int, m: Int, p: Int) {
    if (p < SHORT_ROW) {
        for (i in 0 until n) for (k in 0 until m) {
            val x = a[i * m + k]
            for (j in 0 until p) c[i * p + j] += x * b[k * p + j]
        }
        return
    }
    val rows = b.toRows(m, p)
    val sum = DoubleArray(p)
    for (i in 0 until n) {
        sum.fill(0.0)
        for (k in 0 until m - 1 step 2) {
            val x = a[i * m + k]
            val y = a[i * m + k + 1]
            val u = rows[k]
            val v = rows[k + 1]
            for (j in 0 until p) sum[j] = sum[j] + x * u[j] + y * v[j]
        }
        if (m % 2 == 1) {
            val x = a[i * m + m - 1]
            val u = rows[m - 1]
            for (j in 0 until p) sum[j] += x * u[j]
        }
        sum.copyInto(c, i * p)
    }
}

// The same for complex matrices, element (i, j) of an n×m one being the pair at 2·(i·m + j).

private fun matMulComplex(a: FloatArray, b: FloatArray, c: FloatArray, n: Int, m: Int, p: Int) {
    val re = b.toRows(m, p, 0)
    val im = b.toRows(m, p, 1)
    val sumRe = FloatArray(p)
    val sumIm = FloatArray(p)
    for (i in 0 until n) {
        sumRe.fill(0f)
        sumIm.fill(0f)
        for (k in 0 until m) {
            addScaledRow(sumRe, sumIm, re[k], im[k], a[2 * (i * m + k)], a[2 * (i * m + k) + 1], 0, p)
        }
        for (j in 0 until p) {
            c[2 * (i * p + j)] = sumRe[j]
            c[2 * (i * p + j) + 1] = sumIm[j]
        }
    }
}

private fun matMulComplex(a: DoubleArray, b: DoubleArray, c: DoubleArray, n: Int, m: Int, p: Int) {
    val re = b.toRows(m, p, 0)
    val im = b.toRows(m, p, 1)
    val sumRe = DoubleArray(p)
    val sumIm = DoubleArray(p)
    for (i in 0 until n) {
        sumRe.fill(0.0)
        sumIm.fill(0.0)
        for (k in 0 until m) {
            addScaledRow(sumRe, sumIm, re[k], im[k], a[2 * (i * m + k)], a[2 * (i * m + k) + 1], 0, p)
        }
        for (j in 0 until p) {
            c[2 * (i * p + j)] = sumRe[j]
            c[2 * (i * p + j) + 1] = sumIm[j]
        }
    }
}

/*
 * dot is Σ a[aOffset + k·aStride] · b[bOffset + k·bStride], k < n.
 *
 * Adjacent elements have a loop of their own. For the integer types the JVM vectorizes it, so short vectors stay
 * out of it, see SHORT_ROW. The floating-point types add up four sums at once there, as an addition waits for the
 * previous one, and add in order once more if that has left the range: four sums may overflow where one does not.
 */

private fun dot(a: ByteArray, aOffset: Int, aStride: Int, b: ByteArray, bOffset: Int, bStride: Int, n: Int): Int {
    var sum = 0
    if (aStride == 1 && bStride == 1 && n >= SHORT_ROW) {
        for (k in 0 until n) sum += a[aOffset + k] * b[bOffset + k]
    } else {
        for (k in 0 until n) sum += a[aOffset + k * aStride] * b[bOffset + k * bStride]
    }
    return sum
}

private fun dot(a: ShortArray, aOffset: Int, aStride: Int, b: ShortArray, bOffset: Int, bStride: Int, n: Int): Int {
    var sum = 0
    if (aStride == 1 && bStride == 1 && n >= SHORT_ROW) {
        for (k in 0 until n) sum += a[aOffset + k] * b[bOffset + k]
    } else {
        for (k in 0 until n) sum += a[aOffset + k * aStride] * b[bOffset + k * bStride]
    }
    return sum
}

private fun dot(a: IntArray, aOffset: Int, aStride: Int, b: IntArray, bOffset: Int, bStride: Int, n: Int): Int {
    var sum = 0
    if (aStride == 1 && bStride == 1 && n >= SHORT_ROW) {
        for (k in 0 until n) sum += a[aOffset + k] * b[bOffset + k]
    } else {
        for (k in 0 until n) sum += a[aOffset + k * aStride] * b[bOffset + k * bStride]
    }
    return sum
}

private fun dot(a: LongArray, aOffset: Int, aStride: Int, b: LongArray, bOffset: Int, bStride: Int, n: Int): Long {
    var sum = 0L
    if (aStride == 1 && bStride == 1 && n >= SHORT_ROW) {
        for (k in 0 until n) sum += a[aOffset + k] * b[bOffset + k]
    } else {
        for (k in 0 until n) sum += a[aOffset + k * aStride] * b[bOffset + k * bStride]
    }
    return sum
}

private fun dot(a: FloatArray, aOffset: Int, aStride: Int, b: FloatArray, bOffset: Int, bStride: Int, n: Int): Float {
    var s0 = 0f
    var s1 = 0f
    var s2 = 0f
    var s3 = 0f
    var k = 0
    if (aStride == 1 && bStride == 1) {
        while (k < n - 3) {
            s0 += a[aOffset + k] * b[bOffset + k]
            s1 += a[aOffset + k + 1] * b[bOffset + k + 1]
            s2 += a[aOffset + k + 2] * b[bOffset + k + 2]
            s3 += a[aOffset + k + 3] * b[bOffset + k + 3]
            k += 4
        }
    }
    while (k < n) {
        s0 += a[aOffset + k * aStride] * b[bOffset + k * bStride]
        k++
    }
    val sum = (s0 + s1) + (s2 + s3)
    if (sum.isFinite()) return sum
    var inOrder = 0f
    for (i in 0 until n) inOrder += a[aOffset + i * aStride] * b[bOffset + i * bStride]
    return inOrder
}

private fun dot(
    a: DoubleArray, aOffset: Int, aStride: Int, b: DoubleArray, bOffset: Int, bStride: Int, n: Int
): Double {
    var s0 = 0.0
    var s1 = 0.0
    var s2 = 0.0
    var s3 = 0.0
    var k = 0
    if (aStride == 1 && bStride == 1) {
        while (k < n - 3) {
            s0 += a[aOffset + k] * b[bOffset + k]
            s1 += a[aOffset + k + 1] * b[bOffset + k + 1]
            s2 += a[aOffset + k + 2] * b[bOffset + k + 2]
            s3 += a[aOffset + k + 3] * b[bOffset + k + 3]
            k += 4
        }
    }
    while (k < n) {
        s0 += a[aOffset + k * aStride] * b[bOffset + k * bStride]
        k++
    }
    val sum = (s0 + s1) + (s2 + s3)
    if (sum.isFinite()) return sum
    var inOrder = 0.0
    for (i in 0 until n) inOrder += a[aOffset + i * aStride] * b[bOffset + i * bStride]
    return inOrder
}

// The same, not conjugated, for complex elements; the product goes to element `at` of `result`.

private fun dotComplex(
    a: FloatArray, aOffset: Int, aStride: Int, b: FloatArray, bOffset: Int, bStride: Int, n: Int,
    result: FloatArray, at: Int
) {
    var re = 0f
    var im = 0f
    for (k in 0 until n) {
        val i = 2 * (aOffset + k * aStride)
        val j = 2 * (bOffset + k * bStride)
        re += a[i] * b[j] - a[i + 1] * b[j + 1]
        im += a[i] * b[j + 1] + a[i + 1] * b[j]
    }
    result[2 * at] = re
    result[2 * at + 1] = im
}

private fun dotComplex(
    a: DoubleArray, aOffset: Int, aStride: Int, b: DoubleArray, bOffset: Int, bStride: Int, n: Int,
    result: DoubleArray, at: Int
) {
    var re = 0.0
    var im = 0.0
    for (k in 0 until n) {
        val i = 2 * (aOffset + k * aStride)
        val j = 2 * (bOffset + k * bStride)
        re += a[i] * b[j] - a[i + 1] * b[j + 1]
        im += a[i] * b[j + 1] + a[i + 1] * b[j]
    }
    result[2 * at] = re
    result[2 * at + 1] = im
}
