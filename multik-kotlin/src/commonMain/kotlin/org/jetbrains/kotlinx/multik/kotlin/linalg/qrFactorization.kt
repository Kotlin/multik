package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import kotlin.math.min

/** Returns Q and R of the reduced decomposition [mat] = Q·R, computed in [dtype]. */
internal fun <T, O : Any> qr(mat: MultiArray<T, D2>, dtype: DataType): Pair<D2Array<O>, D2Array<O>> {
    val (rows, cols) = mat.shape
    val k = min(rows, cols)
    val a = mat.packed<T, O>(dtype)
    val q = mk.zeros<O, D2>(intArrayOf(rows, k), dtype)
    val r = mk.zeros<O, D2>(intArrayOf(k, cols), dtype)
    when (dtype) {
        DataType.FloatDataType -> qr(a.getFloatArray(), rows, cols, q.data.getFloatArray(), r.data.getFloatArray())
        DataType.DoubleDataType ->
            qr(a.getDoubleArray(), rows, cols, q.data.getDoubleArray(), r.data.getDoubleArray())
        DataType.ComplexFloatDataType ->
            qrComplex(a.getFloatArray(), rows, cols, q.data.getFloatArray(), r.data.getFloatArray())
        DataType.ComplexDoubleDataType ->
            qrComplex(a.getDoubleArray(), rows, cols, q.data.getDoubleArray(), r.data.getDoubleArray())
        else -> throw UnsupportedOperationException("`qr` is not supported for ${dtype.name}.")
    }
    return Pair(q, r)
}

/**
 * Householder QR of the row-major [rows]×[cols] matrix [matrix], k = min([rows], [cols]): writes Q to the row-major
 * [rows]×k matrix [q] and R to the k×[cols] matrix [r], which must be zero.
 *
 * The reflector H(j) turns column `j` into a column of R and stays below its diagonal; Q = H(0)·H(1)·… is then
 * built in the place of the reflectors, from the last one to the first.
 */
private fun qr(matrix: FloatArray, rows: Int, cols: Int, q: FloatArray, r: FloatArray) {
    val k = min(rows, cols)
    val a = matrix.toRows(rows, cols)
    val tau = FloatArray(k)
    val buffer = FloatArray(rows)
    val work = FloatArray(cols)
    for (j in 0 until k) {
        tau[j] = reflector(a, j, j, buffer)
        applyReflector(a, j, j, tau[j], j + 1, cols, work)
    }
    for (i in 0 until k) a[i].copyInto(r, i * cols + i, i, cols)
    for (j in k - 1 downTo 0) {
        applyReflector(a, j, j, tau[j], j + 1, k, work)
        for (i in 0 until j) a[i][j] = 0f
        a[j][j] = 1f - tau[j]
        for (i in j + 1 until rows) a[i][j] *= -tau[j]
    }
    a.joinInto(q, 0, k)
}

/** @see qr */
private fun qr(matrix: DoubleArray, rows: Int, cols: Int, q: DoubleArray, r: DoubleArray) {
    val k = min(rows, cols)
    val a = matrix.toRows(rows, cols)
    val tau = DoubleArray(k)
    val buffer = DoubleArray(rows)
    val work = DoubleArray(cols)
    for (j in 0 until k) {
        tau[j] = reflector(a, j, j, buffer)
        applyReflector(a, j, j, tau[j], j + 1, cols, work)
    }
    for (i in 0 until k) a[i].copyInto(r, i * cols + i, i, cols)
    for (j in k - 1 downTo 0) {
        applyReflector(a, j, j, tau[j], j + 1, k, work)
        for (i in 0 until j) a[i][j] = 0.0
        a[j][j] = 1.0 - tau[j]
        for (i in j + 1 until rows) a[i][j] *= -tau[j]
    }
    a.joinInto(q, 0, k)
}

/**
 * [qr] of a complex matrix, element (i, j) of which is the pair at `2·(i·cols + j)`: R = H(k-1)ᴴ·…·H(0)ᴴ·a has a
 * real diagonal.
 */
private fun qrComplex(matrix: FloatArray, rows: Int, cols: Int, q: FloatArray, r: FloatArray) {
    val k = min(rows, cols)
    val re = matrix.toRows(rows, cols, 0)
    val im = matrix.toRows(rows, cols, 1)
    val tauRe = FloatArray(k)
    val tauIm = FloatArray(k)
    val tau = FloatArray(2)
    val buffer = FloatArray(2 * rows)
    val workRe = FloatArray(cols)
    val workIm = FloatArray(cols)
    for (j in 0 until k) {
        reflectorComplex(re, im, j, j, buffer, tau)
        tauRe[j] = tau[0]
        tauIm[j] = tau[1]
        applyReflectorComplex(re, im, j, j, tauRe[j], -tauIm[j], j + 1, cols, workRe, workIm)
    }
    for (i in 0 until k) for (j in i until cols) {
        r[2 * (i * cols + j)] = re[i][j]
        r[2 * (i * cols + j) + 1] = im[i][j]
    }
    for (j in k - 1 downTo 0) {
        applyReflectorComplex(re, im, j, j, tauRe[j], tauIm[j], j + 1, k, workRe, workIm)
        for (i in 0 until j) {
            re[i][j] = 0f
            im[i][j] = 0f
        }
        re[j][j] = 1f - tauRe[j]
        im[j][j] = -tauIm[j]
        for (i in j + 1 until rows) {
            val x = re[i][j]
            val y = im[i][j]
            re[i][j] = tauIm[j] * y - tauRe[j] * x
            im[i][j] = -tauRe[j] * y - tauIm[j] * x
        }
    }
    re.joinInto(q, 0, k, 0)
    im.joinInto(q, 0, k, 1)
}

/** @see qrComplex */
private fun qrComplex(matrix: DoubleArray, rows: Int, cols: Int, q: DoubleArray, r: DoubleArray) {
    val k = min(rows, cols)
    val re = matrix.toRows(rows, cols, 0)
    val im = matrix.toRows(rows, cols, 1)
    val tauRe = DoubleArray(k)
    val tauIm = DoubleArray(k)
    val tau = DoubleArray(2)
    val buffer = DoubleArray(2 * rows)
    val workRe = DoubleArray(cols)
    val workIm = DoubleArray(cols)
    for (j in 0 until k) {
        reflectorComplex(re, im, j, j, buffer, tau)
        tauRe[j] = tau[0]
        tauIm[j] = tau[1]
        applyReflectorComplex(re, im, j, j, tauRe[j], -tauIm[j], j + 1, cols, workRe, workIm)
    }
    for (i in 0 until k) for (j in i until cols) {
        r[2 * (i * cols + j)] = re[i][j]
        r[2 * (i * cols + j) + 1] = im[i][j]
    }
    for (j in k - 1 downTo 0) {
        applyReflectorComplex(re, im, j, j, tauRe[j], tauIm[j], j + 1, k, workRe, workIm)
        for (i in 0 until j) {
            re[i][j] = 0.0
            im[i][j] = 0.0
        }
        re[j][j] = 1.0 - tauRe[j]
        im[j][j] = -tauIm[j]
        for (i in j + 1 until rows) {
            val x = re[i][j]
            val y = im[i][j]
            re[i][j] = tauIm[j] * y - tauRe[j] * x
            im[i][j] = -tauRe[j] * y - tauIm[j] * x
        }
    }
    re.joinInto(q, 0, k, 0)
    im.joinInto(q, 0, k, 1)
}
