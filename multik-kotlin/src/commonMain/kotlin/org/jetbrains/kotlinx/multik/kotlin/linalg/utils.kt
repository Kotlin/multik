package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.ImmutableMemoryView
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import org.jetbrains.kotlinx.multik.ndarray.operations.toType

/**
 * Rows shorter than this have loops of their own: the JVM compiles a loop for the lengths it has run with, and one
 * compiled for a few elements stays without vectorization for long rows.
 */
internal const val SHORT_ROW = 10

internal fun requireSquare(shape: IntArray) {
    require(shape[0] == shape[1]) { "Square matrix expected, shape=(${shape[0]}, ${shape[1]}) given" }
}

internal fun requireDotShape(aShape: IntArray, bShape: IntArray) = require(aShape[1] == bShape[0]) {
    "Shapes mismatch: shapes " +
            "${aShape.joinToString(prefix = "(", postfix = ")")} and " +
            "${bShape.joinToString(prefix = "(", postfix = ")")} not aligned: " +
            "${aShape[1]} (dim 1) != ${bShape[0]} (dim 0)"
}

/**
 * The elements in row-major order: the storage of this matrix when it is laid out so, a copy otherwise. The check is
 * that of `consistent`, which allocates.
 */
internal fun <T> MultiArray<T, D2>.packed(): ImmutableMemoryView<T> {
    val (rows, cols) = shape
    val (rowStride, colStride) = strides
    val isPacked = offset == 0 && rowStride == cols && colStride == 1 && data.size == rows * cols
    return if (isPacked) data else deepCopy().data
}

/** The elements converted to [dtype], in row-major order: the storage of this matrix when it is laid out so. */
@Suppress("UNCHECKED_CAST")
internal fun <T, O : Any> MultiArray<T, D2>.packed(dtype: DataType): ImmutableMemoryView<O> =
    if (this.dtype == dtype) packed() as ImmutableMemoryView<O>
    else toType<T, O, D2>(dtype, CopyStrategy.MEANINGFUL).data

/*
 * The decompositions and the matrix product work on a matrix as an array of its rows: the JVM vectorizes a loop over
 * two arrays with one index, but not a loop over two parts of one array. A complex matrix is two such arrays, of the
 * real and of the imaginary parts.
 */

/** Splits a row-major matrix of [rows] rows and [cols] columns into its rows. */
internal fun FloatArray.toRows(rows: Int, cols: Int): Array<FloatArray> =
    Array(rows) { i -> copyOfRange(i * cols, (i + 1) * cols) }

/** @see toRows */
internal fun DoubleArray.toRows(rows: Int, cols: Int): Array<DoubleArray> =
    Array(rows) { i -> copyOfRange(i * cols, (i + 1) * cols) }

/**
 * Splits the real ([part] 0) or the imaginary ([part] 1) parts of a row-major complex matrix of [rows] rows and
 * [cols] columns into rows: element (i, j) is the pair at `2·(i·cols + j)`.
 */
internal fun FloatArray.toRows(rows: Int, cols: Int, part: Int): Array<FloatArray> =
    Array(rows) { i -> FloatArray(cols) { j -> this[2 * (i * cols + j) + part] } }

/** @see toRows */
internal fun DoubleArray.toRows(rows: Int, cols: Int, part: Int): Array<DoubleArray> =
    Array(rows) { i -> DoubleArray(cols) { j -> this[2 * (i * cols + j) + part] } }

/** Writes the columns [from] until [until] of these rows to the row-major matrix [destination]. */
internal fun Array<FloatArray>.joinInto(destination: FloatArray, from: Int, until: Int) {
    for (i in indices) this[i].copyInto(destination, i * (until - from), from, until)
}

/** @see joinInto */
internal fun Array<DoubleArray>.joinInto(destination: DoubleArray, from: Int, until: Int) {
    for (i in indices) this[i].copyInto(destination, i * (until - from), from, until)
}

/**
 * Writes the columns [from] until [until] of these rows to the real ([part] 0) or the imaginary ([part] 1) parts of
 * the row-major complex matrix [destination].
 */
internal fun Array<FloatArray>.joinInto(destination: FloatArray, from: Int, until: Int, part: Int) {
    val cols = until - from
    for (i in indices) {
        val row = this[i]
        for (j in 0 until cols) destination[2 * (i * cols + j) + part] = row[from + j]
    }
}

/** @see joinInto */
internal fun Array<DoubleArray>.joinInto(destination: DoubleArray, from: Int, until: Int, part: Int) {
    val cols = until - from
    for (i in indices) {
        val row = this[i]
        for (j in 0 until cols) destination[2 * (i * cols + j) + part] = row[from + j]
    }
}

/**
 * Adds the elements [from] until [until] of [source] times [factor] to those of [target].
 *
 * The two loops are the same on purpose, see [SHORT_ROW]. The function is inline for each caller to have loops of
 * its own, which the JVM compiles for the rows of that caller.
 */
@Suppress("NOTHING_TO_INLINE")
internal inline fun addScaledRow(target: FloatArray, source: FloatArray, factor: Float, from: Int, until: Int) {
    if (until - from < SHORT_ROW) {
        for (j in from until until) target[j] += factor * source[j]
    } else {
        for (j in from until until) target[j] += factor * source[j]
    }
}

/** @see addScaledRow */
@Suppress("NOTHING_TO_INLINE")
internal inline fun addScaledRow(target: DoubleArray, source: DoubleArray, factor: Double, from: Int, until: Int) {
    if (until - from < SHORT_ROW) {
        for (j in from until until) target[j] += factor * source[j]
    } else {
        for (j in from until until) target[j] += factor * source[j]
    }
}

/**
 * Adds the elements [from] until [until] of the complex source row times [re] + i·[im] to those of the target row,
 * as the real [addScaledRow] does.
 */
@Suppress("NOTHING_TO_INLINE")
internal inline fun addScaledRow(
    targetRe: FloatArray, targetIm: FloatArray, sourceRe: FloatArray, sourceIm: FloatArray,
    re: Float, im: Float, from: Int, until: Int
) {
    if (until - from < SHORT_ROW) {
        for (j in from until until) {
            val x = sourceRe[j]
            val y = sourceIm[j]
            targetRe[j] += re * x - im * y
            targetIm[j] += re * y + im * x
        }
    } else {
        for (j in from until until) {
            val x = sourceRe[j]
            val y = sourceIm[j]
            targetRe[j] += re * x - im * y
            targetIm[j] += re * y + im * x
        }
    }
}

/** @see addScaledRow */
@Suppress("NOTHING_TO_INLINE")
internal inline fun addScaledRow(
    targetRe: DoubleArray, targetIm: DoubleArray, sourceRe: DoubleArray, sourceIm: DoubleArray,
    re: Double, im: Double, from: Int, until: Int
) {
    if (until - from < SHORT_ROW) {
        for (j in from until until) {
            val x = sourceRe[j]
            val y = sourceIm[j]
            targetRe[j] += re * x - im * y
            targetIm[j] += re * y + im * x
        }
    } else {
        for (j in from until until) {
            val x = sourceRe[j]
            val y = sourceIm[j]
            targetRe[j] += re * x - im * y
            targetIm[j] += re * y + im * x
        }
    }
}
