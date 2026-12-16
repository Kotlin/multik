package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.linalg.Norm
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

// Below this value a sum of squares may have lost digits to underflow.
private const val SMALLEST_EXACT_SUM_OF_SQUARES = 1e-280

internal fun matrixNorm(mat: MultiArray<Double, D2>, norm: Norm): Double {
    val m = mat.inMemoryOrder()
    val a = m.data.getDoubleArray()
    val (rows, cols) = m.shape
    val (rowStride, colStride) = m.strides
    return when (if (m === mat) norm else norm.ofTranspose()) {
        Norm.Max -> maxAbs(a, m.offset, rowStride, colStride, rows, cols)
        Norm.Fro -> euclideanNorm(a, m.offset, rowStride, colStride, rows, cols)
        Norm.Inf -> maxAbsRowSum(a, m.offset, rowStride, colStride, rows, cols)
        Norm.N1 -> maxAbsColumnSum(a, m.offset, rowStride, colStride, rows, cols)
    }
}

internal fun matrixNormF(mat: MultiArray<Float, D2>, norm: Norm): Float {
    val m = mat.inMemoryOrder()
    val a = m.data.getFloatArray()
    val (rows, cols) = m.shape
    val (rowStride, colStride) = m.strides
    return when (if (m === mat) norm else norm.ofTranspose()) {
        Norm.Max -> maxAbs(a, m.offset, rowStride, colStride, rows, cols)
        Norm.Fro -> euclideanNorm(a, m.offset, rowStride, colStride, rows, cols).toFloat()
        Norm.Inf -> maxAbsRowSum(a, m.offset, rowStride, colStride, rows, cols)
        Norm.N1 -> maxAbsColumnSum(a, m.offset, rowStride, colStride, rows, cols)
    }
}

/** This matrix, or its transpose if that one is the matrix whose rows lie along the memory. */
private fun <T> MultiArray<T, D2>.inMemoryOrder(): MultiArray<T, D2> =
    if (strides[1] <= strides[0]) this else transpose()

/** The norm of a matrix that equals this norm of its transpose. */
private fun Norm.ofTranspose(): Norm = when (this) {
    Norm.N1 -> Norm.Inf
    Norm.Inf -> Norm.N1
    Norm.Max, Norm.Fro -> this
}

/** The Euclidean norm of the elements [from] until [until] of [a]. */
internal fun euclideanNorm(a: DoubleArray, from: Int, until: Int): Double =
    euclideanNorm(a, from, 0, 1, 1, until - from)

/** The Euclidean norm of the elements [from] until [until] of [a]. */
internal fun euclideanNorm(a: FloatArray, from: Int, until: Int): Double =
    euclideanNorm(a, from, 0, 1, 1, until - from)

private fun maxAbs(a: DoubleArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int): Double {
    var result = 0.0
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) {
            val x = abs(a[start + j * colStride])
            // A NaN is not less than or equal to anything.
            if (!(x <= result)) {
                if (x.isNaN()) return x
                result = x
            }
        }
    }
    return result
}

private fun maxAbs(a: FloatArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int): Float {
    var result = 0f
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) {
            val x = abs(a[start + j * colStride])
            // A NaN is not less than or equal to anything.
            if (!(x <= result)) {
                if (x.isNaN()) return x
                result = x
            }
        }
    }
    return result
}

private fun maxAbsRowSum(
    a: DoubleArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Double {
    var result = 0.0
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        var sum = 0.0
        for (j in 0 until cols) sum += abs(a[start + j * colStride])
        result = max(result, sum)
    }
    return result
}

private fun maxAbsRowSum(
    a: FloatArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Float {
    var result = 0f
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        var sum = 0f
        for (j in 0 until cols) sum += abs(a[start + j * colStride])
        result = max(result, sum)
    }
    return result
}

private fun maxAbsColumnSum(
    a: DoubleArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Double {
    val sums = DoubleArray(cols)
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) sums[j] += abs(a[start + j * colStride])
    }
    return sums.fold(0.0, ::max)
}

private fun maxAbsColumnSum(
    a: FloatArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Float {
    val sums = FloatArray(cols)
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) sums[j] += abs(a[start + j * colStride])
    }
    return sums.fold(0f, ::max)
}

/** Scales the elements by the largest of them when the sum of their squares overflows or underflows. */
private fun euclideanNorm(
    a: DoubleArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Double {
    var sum = 0.0
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) {
            val x = a[start + j * colStride]
            sum += x * x
        }
    }
    if (sum >= SMALLEST_EXACT_SUM_OF_SQUARES && sum < Double.POSITIVE_INFINITY) return sqrt(sum)

    val scale = maxAbs(a, offset, rowStride, colStride, rows, cols)
    if (scale == 0.0 || !scale.isFinite()) return scale
    sum = 0.0
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) {
            val x = a[start + j * colStride] / scale
            sum += x * x
        }
    }
    return scale * sqrt(sum)
}

/** The squares of `Float` values neither overflow nor underflow in `Double`. */
private fun euclideanNorm(
    a: FloatArray, offset: Int, rowStride: Int, colStride: Int, rows: Int, cols: Int
): Double {
    var sum = 0.0
    for (i in 0 until rows) {
        val start = offset + i * rowStride
        for (j in 0 until cols) {
            val x = a[start + j * colStride].toDouble()
            sum += x * x
        }
    }
    return sqrt(sum)
}
