package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.Dim2
import org.jetbrains.kotlinx.multik.ndarray.data.ImmutableMemoryView
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import org.jetbrains.kotlinx.multik.ndarray.operations.toType

/** Solves [a]·x = [b] in [dtype]. */
internal fun <T, O : Any, D : Dim2> solve(a: MultiArray<T, D2>, b: MultiArray<T, D>, dtype: DataType): NDArray<O, D> {
    requireSquare(a.shape)
    requireDotShape(a.shape, b.shape)
    val x = b.toType<T, O, D>(dtype, CopyStrategy.MEANINGFUL)
    solveInPlace(a.packed<T, O>(dtype), x)
    return x
}

/** Inverts [mat] in [dtype]. */
internal fun <T, O : Any> inv(mat: MultiArray<T, D2>, dtype: DataType): NDArray<O, D2> {
    requireSquare(mat.shape)
    val x = mk.identity<O>(mat.shape[0], dtype)
    solveInPlace(mat.packed<T, O>(dtype), x)
    return x
}

/** Replaces the packed [b] with the solution of a·x = b, where [a] is a square matrix in row-major order. */
private fun solveInPlace(a: ImmutableMemoryView<*>, b: NDArray<*, *>) {
    val n = b.shape[0]
    val columns = if (b.dim.d == 2) b.shape[1] else 1
    when (b.dtype) {
        DataType.FloatDataType -> solveInPlace(a.getFloatArray(), n, b.data.getFloatArray(), columns)
        DataType.DoubleDataType -> solveInPlace(a.getDoubleArray(), n, b.data.getDoubleArray(), columns)
        DataType.ComplexFloatDataType -> solveComplexInPlace(a.getFloatArray(), n, b.data.getFloatArray(), columns)
        DataType.ComplexDoubleDataType ->
            solveComplexInPlace(a.getDoubleArray(), n, b.data.getDoubleArray(), columns)
        else -> throw UnsupportedOperationException("`solve` is not supported for ${b.dtype.name}.")
    }
}

private fun singularMatrix(pivot: Int): ArithmeticException =
    ArithmeticException("Matrix is singular: U(${pivot + 1}, ${pivot + 1}) is exactly zero.")

/**
 * Row i of the augmented matrix (a | b): row i of the row-major [n]×[n] matrix [a], then row i of the
 * [n]×[columns] matrix [b].
 */
private fun augmentedRows(a: FloatArray, b: FloatArray, n: Int, columns: Int): Array<FloatArray> = Array(n) { i ->
    FloatArray(n + columns).also {
        a.copyInto(it, 0, i * n, (i + 1) * n)
        b.copyInto(it, n, i * columns, (i + 1) * columns)
    }
}

/** @see augmentedRows */
private fun augmentedRows(a: DoubleArray, b: DoubleArray, n: Int, columns: Int): Array<DoubleArray> = Array(n) { i ->
    DoubleArray(n + columns).also {
        a.copyInto(it, 0, i * n, (i + 1) * n)
        b.copyInto(it, n, i * columns, (i + 1) * columns)
    }
}

/** [augmentedRows] of the real ([part] 0) or the imaginary ([part] 1) parts of complex matrices, see [toRows]. */
private fun augmentedRows(a: FloatArray, b: FloatArray, n: Int, columns: Int, part: Int): Array<FloatArray> =
    Array(n) { i ->
        FloatArray(n + columns) { j ->
            if (j < n) a[2 * (i * n + j) + part] else b[2 * (i * columns + j - n) + part]
        }
    }

/** @see augmentedRows */
private fun augmentedRows(a: DoubleArray, b: DoubleArray, n: Int, columns: Int, part: Int): Array<DoubleArray> =
    Array(n) { i ->
        DoubleArray(n + columns) { j ->
            if (j < n) a[2 * (i * n + j) + part] else b[2 * (i * columns + j - n) + part]
        }
    }

/**
 * Replaces the row-major [n]×[columns] matrix [b] with the solution of a·x = b for the row-major [n]×[n] matrix [a]:
 * eliminates the augmented matrix (a | b) with partial pivoting, which leaves (U | L⁻¹·Pᵀ·b), then substitutes
 * backward through U.
 */
private fun solveInPlace(a: FloatArray, n: Int, b: FloatArray, columns: Int) {
    val width = n + columns
    val rows = augmentedRows(a, b, n, columns)
    luInPlace(rows, width)
    for (k in 0 until n) if (rows[k][k] == 0f) throw singularMatrix(k)
    for (k in n - 1 downTo 0) {
        val row = rows[k]
        val diagonal = row[k]
        for (j in n until width) row[j] /= diagonal
        for (i in 0 until k) {
            val u = rows[i][k]
            if (u != 0f) addScaledRow(rows[i], row, -u, n, width)
        }
    }
    rows.joinInto(b, n, width)
}

/** @see solveInPlace */
private fun solveInPlace(a: DoubleArray, n: Int, b: DoubleArray, columns: Int) {
    val width = n + columns
    val rows = augmentedRows(a, b, n, columns)
    luInPlace(rows, width)
    for (k in 0 until n) if (rows[k][k] == 0.0) throw singularMatrix(k)
    for (k in n - 1 downTo 0) {
        val row = rows[k]
        val diagonal = row[k]
        for (j in n until width) row[j] /= diagonal
        for (i in 0 until k) {
            val u = rows[i][k]
            if (u != 0.0) addScaledRow(rows[i], row, -u, n, width)
        }
    }
    rows.joinInto(b, n, width)
}

/** [solveInPlace] for complex matrices: element (i, j) of [a] is the pair at `2·(i·n + j)`. */
private fun solveComplexInPlace(a: FloatArray, n: Int, b: FloatArray, columns: Int) {
    val width = n + columns
    val re = augmentedRows(a, b, n, columns, 0)
    val im = augmentedRows(a, b, n, columns, 1)
    luComplexInPlace(re, im, width)
    for (k in 0 until n) if (re[k][k] == 0f && im[k][k] == 0f) throw singularMatrix(k)
    val inverse = FloatArray(2)
    for (k in n - 1 downTo 0) {
        val rowRe = re[k]
        val rowIm = im[k]
        val scale = splitReciprocal(rowRe[k], rowIm[k], inverse)
        if (scale != 1f) for (j in n until width) {
            rowRe[j] *= scale
            rowIm[j] *= scale
        }
        val (inverseRe, inverseIm) = inverse
        for (j in n until width) {
            val x = rowRe[j]
            val y = rowIm[j]
            rowRe[j] = x * inverseRe - y * inverseIm
            rowIm[j] = x * inverseIm + y * inverseRe
        }
        for (i in 0 until k) {
            val uRe = re[i][k]
            val uIm = im[i][k]
            if (uRe != 0f || uIm != 0f) addScaledRow(re[i], im[i], rowRe, rowIm, -uRe, -uIm, n, width)
        }
    }
    re.joinInto(b, n, width, 0)
    im.joinInto(b, n, width, 1)
}

/** @see solveComplexInPlace */
private fun solveComplexInPlace(a: DoubleArray, n: Int, b: DoubleArray, columns: Int) {
    val width = n + columns
    val re = augmentedRows(a, b, n, columns, 0)
    val im = augmentedRows(a, b, n, columns, 1)
    luComplexInPlace(re, im, width)
    for (k in 0 until n) if (re[k][k] == 0.0 && im[k][k] == 0.0) throw singularMatrix(k)
    val inverse = DoubleArray(2)
    for (k in n - 1 downTo 0) {
        val rowRe = re[k]
        val rowIm = im[k]
        val scale = splitReciprocal(rowRe[k], rowIm[k], inverse)
        if (scale != 1.0) for (j in n until width) {
            rowRe[j] *= scale
            rowIm[j] *= scale
        }
        val (inverseRe, inverseIm) = inverse
        for (j in n until width) {
            val x = rowRe[j]
            val y = rowIm[j]
            rowRe[j] = x * inverseRe - y * inverseIm
            rowIm[j] = x * inverseIm + y * inverseRe
        }
        for (i in 0 until k) {
            val uRe = re[i][k]
            val uIm = im[i][k]
            if (uRe != 0.0 || uIm != 0.0) addScaledRow(re[i], im[i], rowRe, rowIm, -uRe, -uIm, n, width)
        }
    }
    re.joinInto(b, n, width, 0)
    im.joinInto(b, n, width, 1)
}
