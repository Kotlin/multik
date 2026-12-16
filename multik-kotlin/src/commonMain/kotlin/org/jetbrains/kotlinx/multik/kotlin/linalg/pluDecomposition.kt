package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import org.jetbrains.kotlinx.multik.ndarray.operations.toType
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

// 2⁶⁴ and 2⁵¹². A number between the reciprocal of one of them and it is in the middle of the range of its type:
// its own reciprocal is far from overflow and underflow.
private const val FLOAT_MIDDLE = 1.8446744E19f
private const val DOUBLE_MIDDLE = 1.3407807929942597E154

/** Returns P, L and U of [mat] = P·L·U, computed in [dtype]. */
internal fun <T, O : Any> plu(mat: MultiArray<T, D2>, dtype: DataType): Triple<D2Array<O>, D2Array<O>, D2Array<O>> {
    val (rows, cols) = mat.shape
    val k = min(rows, cols)
    val lu = mat.toType<T, O, D2>(dtype, CopyStrategy.MEANINGFUL).data
    val pivots = when (dtype) {
        DataType.FloatDataType -> luInPlace(lu.getFloatArray(), rows, cols)
        DataType.DoubleDataType -> luInPlace(lu.getDoubleArray(), rows, cols)
        DataType.ComplexFloatDataType -> luComplexInPlace(lu.getFloatArray(), rows, cols)
        DataType.ComplexDoubleDataType -> luComplexInPlace(lu.getDoubleArray(), rows, cols)
        else -> throw UnsupportedOperationException("`plu` is not supported for ${dtype.name}.")
    }
    val sourceRows = IntArray(rows) { it }
    for (i in pivots.indices) sourceRows[i] = sourceRows[pivots[i]].also { sourceRows[pivots[i]] = sourceRows[i] }

    @Suppress("UNCHECKED_CAST")
    val one = when (dtype) {
        DataType.FloatDataType -> 1f
        DataType.DoubleDataType -> 1.0
        DataType.ComplexFloatDataType -> ComplexFloat.one
        else -> ComplexDouble.one
    } as O
    val p = mk.zeros<O, D2>(intArrayOf(rows, rows), dtype)
    val l = mk.zeros<O, D2>(intArrayOf(rows, k), dtype)
    val u = mk.zeros<O, D2>(intArrayOf(k, cols), dtype)
    for (i in 0 until rows) {
        val row = i * cols
        p.data[sourceRows[i] * rows + i] = one
        lu.copyInto(l.data, i * k, row, row + min(i, k))
        if (i < k) {
            l.data[i * k + i] = one
            lu.copyInto(u.data, row + i, row + i, row + cols)
        }
    }
    return Triple(p, l, u)
}

private fun luInPlace(a: FloatArray, rows: Int, cols: Int): IntArray {
    val split = a.toRows(rows, cols)
    return luInPlace(split, cols).also { split.joinInto(a, 0, cols) }
}

private fun luInPlace(a: DoubleArray, rows: Int, cols: Int): IntArray {
    val split = a.toRows(rows, cols)
    return luInPlace(split, cols).also { split.joinInto(a, 0, cols) }
}

private fun luComplexInPlace(a: FloatArray, rows: Int, cols: Int): IntArray {
    val re = a.toRows(rows, cols, 0)
    val im = a.toRows(rows, cols, 1)
    return luComplexInPlace(re, im, cols).also {
        re.joinInto(a, 0, cols, 0)
        im.joinInto(a, 0, cols, 1)
    }
}

private fun luComplexInPlace(a: DoubleArray, rows: Int, cols: Int): IntArray {
    val re = a.toRows(rows, cols, 0)
    val im = a.toRows(rows, cols, 1)
    return luComplexInPlace(re, im, cols).also {
        re.joinInto(a, 0, cols, 0)
        im.joinInto(a, 0, cols, 1)
    }
}

/**
 * LU factorization with partial pivoting of the matrix with the rows [a] of [cols] columns, in place: U on and
 * above the diagonal, the multipliers of the unit lower triangular L below it. Returns the pivots: to eliminate
 * column `k`, rows `k` and `pivots[k]` were swapped.
 */
internal fun luInPlace(a: Array<FloatArray>, cols: Int): IntArray {
    val pivots = IntArray(min(a.size, cols))
    for (k in pivots.indices) {
        var pivot = k
        for (i in k + 1 until a.size) if (abs(a[i][k]) > abs(a[pivot][k])) pivot = i
        pivots[k] = pivot
        val top = a[pivot]
        a[pivot] = a[k]
        a[k] = top
        val diagonal = top[k]
        if (diagonal == 0f) continue
        for (i in k + 1 until a.size) {
            val row = a[i]
            val l = row[k] / diagonal
            row[k] = l
            if (l != 0f) addScaledRow(row, top, -l, k + 1, cols)
        }
    }
    return pivots
}

/** @see luInPlace */
internal fun luInPlace(a: Array<DoubleArray>, cols: Int): IntArray {
    val pivots = IntArray(min(a.size, cols))
    for (k in pivots.indices) {
        var pivot = k
        for (i in k + 1 until a.size) if (abs(a[i][k]) > abs(a[pivot][k])) pivot = i
        pivots[k] = pivot
        val top = a[pivot]
        a[pivot] = a[k]
        a[k] = top
        val diagonal = top[k]
        if (diagonal == 0.0) continue
        for (i in k + 1 until a.size) {
            val row = a[i]
            val l = row[k] / diagonal
            row[k] = l
            if (l != 0.0) addScaledRow(row, top, -l, k + 1, cols)
        }
    }
    return pivots
}

/**
 * [luInPlace] of a complex matrix, the real parts of its rows in [re] and the imaginary parts in [im]. As in LAPACK,
 * the pivot is the element with the largest |re| + |im|.
 */
internal fun luComplexInPlace(re: Array<FloatArray>, im: Array<FloatArray>, cols: Int): IntArray {
    val pivots = IntArray(min(re.size, cols))
    val inverse = FloatArray(2)
    for (k in pivots.indices) {
        var pivot = k
        var max = abs(re[k][k]) + abs(im[k][k])
        for (i in k + 1 until re.size) {
            val x = abs(re[i][k]) + abs(im[i][k])
            if (x > max) {
                max = x
                pivot = i
            }
        }
        pivots[k] = pivot
        val topRe = re[pivot]
        val topIm = im[pivot]
        re[pivot] = re[k]
        im[pivot] = im[k]
        re[k] = topRe
        im[k] = topIm
        if (max == 0f) continue
        val scale = splitReciprocal(topRe[k], topIm[k], inverse)
        if (scale != 1f) for (i in k + 1 until re.size) {
            re[i][k] *= scale
            im[i][k] *= scale
        }
        val (inverseRe, inverseIm) = inverse
        for (i in k + 1 until re.size) {
            val rowRe = re[i]
            val rowIm = im[i]
            val lRe = rowRe[k] * inverseRe - rowIm[k] * inverseIm
            val lIm = rowRe[k] * inverseIm + rowIm[k] * inverseRe
            rowRe[k] = lRe
            rowIm[k] = lIm
            if (lRe != 0f || lIm != 0f) addScaledRow(rowRe, rowIm, topRe, topIm, -lRe, -lIm, k + 1, cols)
        }
    }
    return pivots
}

/** @see luComplexInPlace */
internal fun luComplexInPlace(re: Array<DoubleArray>, im: Array<DoubleArray>, cols: Int): IntArray {
    val pivots = IntArray(min(re.size, cols))
    val inverse = DoubleArray(2)
    for (k in pivots.indices) {
        var pivot = k
        var max = abs(re[k][k]) + abs(im[k][k])
        for (i in k + 1 until re.size) {
            val x = abs(re[i][k]) + abs(im[i][k])
            if (x > max) {
                max = x
                pivot = i
            }
        }
        pivots[k] = pivot
        val topRe = re[pivot]
        val topIm = im[pivot]
        re[pivot] = re[k]
        im[pivot] = im[k]
        re[k] = topRe
        im[k] = topIm
        if (max == 0.0) continue
        val scale = splitReciprocal(topRe[k], topIm[k], inverse)
        if (scale != 1.0) for (i in k + 1 until re.size) {
            re[i][k] *= scale
            im[i][k] *= scale
        }
        val (inverseRe, inverseIm) = inverse
        for (i in k + 1 until re.size) {
            val rowRe = re[i]
            val rowIm = im[i]
            val lRe = rowRe[k] * inverseRe - rowIm[k] * inverseIm
            val lIm = rowRe[k] * inverseIm + rowIm[k] * inverseRe
            rowRe[k] = lRe
            rowIm[k] = lIm
            if (lRe != 0.0 || lIm != 0.0) addScaledRow(rowRe, rowIm, topRe, topIm, -lRe, -lIm, k + 1, cols)
        }
    }
    return pivots
}

/**
 * Writes the real and the imaginary part of w to [result] and returns the real s, where 1 / ([re] + i·[im]) = s·w.
 * To divide by [re] + i·[im], multiply by s and then by w. s is one for a number in the middle of the range. The
 * reciprocal of a smaller or a larger one may overflow or be subnormal, so there s is a power of two that brings w
 * to the middle.
 */
internal fun splitReciprocal(re: Float, im: Float, result: FloatArray): Float {
    val largest = max(abs(re), abs(im))
    if (largest >= 1 / FLOAT_MIDDLE && largest <= FLOAT_MIDDLE) {
        reciprocal(re, im, result)
        return 1f
    }
    val scale = if (largest > FLOAT_MIDDLE) 1 / FLOAT_MIDDLE else FLOAT_MIDDLE
    reciprocal(re * scale, im * scale, result)
    return scale
}

/** @see splitReciprocal */
internal fun splitReciprocal(re: Double, im: Double, result: DoubleArray): Double {
    val largest = max(abs(re), abs(im))
    if (largest >= 1 / DOUBLE_MIDDLE && largest <= DOUBLE_MIDDLE) {
        reciprocal(re, im, result)
        return 1.0
    }
    val scale = if (largest > DOUBLE_MIDDLE) 1 / DOUBLE_MIDDLE else DOUBLE_MIDDLE
    reciprocal(re * scale, im * scale, result)
    return scale
}

/** Writes the real and the imaginary part of 1 / ([re] + i·[im]) to [result]. */
private fun reciprocal(re: Float, im: Float, result: FloatArray) {
    val scale = abs(re) + abs(im)
    val x = re / scale
    val y = im / scale
    val d = scale * (x * x + y * y)
    result[0] = x / d
    result[1] = -y / d
}

/** @see reciprocal */
private fun reciprocal(re: Double, im: Double, result: DoubleArray) {
    val scale = abs(re) + abs(im)
    val x = re / scale
    val y = im / scale
    val d = scale * (x * x + y * y)
    result[0] = x / d
    result[1] = -y / d
}
