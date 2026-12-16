package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.withSign

// The smallest normal Double and the gap between 1.0 and the next Double: LAPACK's safe minimum and precision.
private const val SAFE_MIN = 2.2250738585072014E-308
private const val ULP = 2.220446049250313E-16

/** Returns the eigenvalues of [mat] in the complex [dtype]; they are computed in double precision. */
internal fun <T, O : Any> eigenvalues(mat: MultiArray<T, D2>, dtype: DataType): D1Array<O> {
    val (re, im) = complexRows(mat)
    val n = re.size
    reduceToHessenberg(re, im, null, null)
    val values = hessenbergEigenvalues(re, im, null, null)

    val result = mk.zeros<O, D1>(intArrayOf(n), dtype)
    when (dtype) {
        DataType.ComplexDoubleDataType -> values.copyInto(result.data.getDoubleArray())
        DataType.ComplexFloatDataType -> {
            val floats = result.data.getFloatArray()
            for (i in values.indices) floats[i] = values[i].toFloat()
        }
        else -> throw UnsupportedOperationException("`eigVals` is not supported for ${dtype.name}.")
    }
    return result
}

/**
 * Returns the Schur decomposition [mat] = Z·T·Zᴴ: the unitary Z and the upper triangular T, whose diagonal holds the
 * eigenvalues of [mat].
 *
 * Only the tests call it so far: it is the first step of `eig`, which this engine does not implement yet.
 */
internal fun <T> schur(mat: MultiArray<T, D2>): Pair<D2Array<ComplexDouble>, D2Array<ComplexDouble>> {
    val (re, im) = complexRows(mat)
    val n = re.size
    val zRe = Array(n) { i -> DoubleArray(n).also { it[i] = 1.0 } }
    val zIm = Array(n) { DoubleArray(n) }
    reduceToHessenberg(re, im, zRe, zIm)
    hessenbergEigenvalues(re, im, zRe, zIm)

    val z = mk.zeros<ComplexDouble, D2>(intArrayOf(n, n), DataType.ComplexDoubleDataType)
    val t = mk.zeros<ComplexDouble, D2>(intArrayOf(n, n), DataType.ComplexDoubleDataType)
    zRe.joinInto(z.data.getDoubleArray(), 0, n, 0)
    zIm.joinInto(z.data.getDoubleArray(), 0, n, 1)
    re.joinInto(t.data.getDoubleArray(), 0, n, 0)
    im.joinInto(t.data.getDoubleArray(), 0, n, 1)
    return Pair(z, t)
}

/** The real and the imaginary parts of the rows of the square matrix [mat]. */
private fun <T> complexRows(mat: MultiArray<T, D2>): Pair<Array<DoubleArray>, Array<DoubleArray>> {
    requireSquare(mat.shape)
    val n = mat.shape[0]
    val elements = mat.packed<T, ComplexDouble>(DataType.ComplexDoubleDataType).getDoubleArray()
    require(elements.none { it.isNaN() }) { "Matrix contains NaN." }
    return Pair(elements.toRows(n, n, 0), elements.toRows(n, n, 1))
}

/*
 * The kernels below work on a complex square matrix h: the real parts of its rows in `re`, the imaginary in `im`.
 * `zRe` and `zIm` are a matrix z of the same layout, or null: z takes every transformation of the columns of h,
 * so the identity becomes the Schur vectors.
 */

/**
 * Reduces the matrix to upper Hessenberg form by a unitary similarity transformation, in place: h becomes Qᴴ·h·Q
 * and z becomes z·Q.
 */
private fun reduceToHessenberg(
    re: Array<DoubleArray>, im: Array<DoubleArray>, zRe: Array<DoubleArray>?, zIm: Array<DoubleArray>?
) {
    val n = re.size
    val tau = DoubleArray(2)
    val buffer = DoubleArray(2 * n)
    val conjugateRe = DoubleArray(n)
    val conjugateIm = DoubleArray(n)
    val workRe = DoubleArray(n)
    val workIm = DoubleArray(n)
    for (k in 0 until n - 2) {
        // Hᴴ zeroes column k below the subdiagonal, and h becomes Hᴴ·h·H.
        reflectorComplex(re, im, k, k + 1, buffer, tau)
        val (tauRe, tauIm) = tau
        if (tauRe == 0.0 && tauIm == 0.0) continue
        conjugateRe[k + 1] = 1.0
        conjugateIm[k + 1] = 0.0
        for (i in k + 2 until n) {
            conjugateRe[i] = re[i][k]
            conjugateIm[i] = -im[i][k]
        }
        timesReflector(re, im, conjugateRe, conjugateIm, tauRe, tauIm, k + 1)
        if (zRe != null && zIm != null) timesReflector(zRe, zIm, conjugateRe, conjugateIm, tauRe, tauIm, k + 1)
        applyReflectorComplex(re, im, k, k + 1, tauRe, -tauIm, k + 1, n, workRe, workIm)
        for (i in k + 2 until n) {
            re[i][k] = 0.0
            im[i][k] = 0.0
        }
    }
}

/**
 * Multiplies the matrix by H = I - tau·v·vᴴ from the right: each row loses (row·v)·tau·vᴴ. vᴴ is
 * [conjugateRe] + i·[conjugateIm], and v is zero before the element [from].
 */
private fun timesReflector(
    re: Array<DoubleArray>, im: Array<DoubleArray>, conjugateRe: DoubleArray, conjugateIm: DoubleArray,
    tauRe: Double, tauIm: Double, from: Int
) {
    val n = conjugateRe.size
    for (i in re.indices) {
        val rowRe = re[i]
        val rowIm = im[i]
        var sumRe = 0.0
        var sumIm = 0.0
        for (j in from until n) {
            sumRe += rowRe[j] * conjugateRe[j] + rowIm[j] * conjugateIm[j]
            sumIm += rowIm[j] * conjugateRe[j] - rowRe[j] * conjugateIm[j]
        }
        val factorRe = sumRe * tauRe - sumIm * tauIm
        val factorIm = sumRe * tauIm + sumIm * tauRe
        addScaledRow(rowRe, rowIm, conjugateRe, conjugateIm, -factorRe, -factorIm, from, n)
    }
}

/**
 * Returns the eigenvalues of an upper Hessenberg matrix, each as its real part and its imaginary part.
 *
 * It is the single-shift QR algorithm of LAPACK's `zlahqr`: the subdiagonal is kept real, a sweep works on the
 * block between two negligible subdiagonal elements, rows and columns `l..i`, and each time the block loses its
 * last row, `h[i, i]` is an eigenvalue.
 *
 * With z the matrix becomes its Schur form T = Zᴴ·h·Z, upper triangular with the eigenvalues on the diagonal, and
 * z becomes z·Z. Without z the matrix is destroyed.
 *
 * @throws ArithmeticException if an eigenvalue is not found in 30·max(10, n) sweeps.
 */
private fun hessenbergEigenvalues(
    re: Array<DoubleArray>, im: Array<DoubleArray>, zRe: Array<DoubleArray>?, zIm: Array<DoubleArray>?
): DoubleArray {
    val n = re.size
    for (i in 1 until n) {
        if (im[i][i - 1] == 0.0) continue
        val norm = hypot(re[i][i - 1], im[i][i - 1])
        val phaseRe = re[i][i - 1] / norm
        val phaseIm = im[i][i - 1] / norm
        re[i][i - 1] = norm
        im[i][i - 1] = 0.0
        scaleRow(re, im, i, i, n, phaseRe, -phaseIm)
        scaleColumn(re, im, i, 0, min(n, i + 2), phaseRe, phaseIm)
        if (zRe != null && zIm != null) scaleColumn(zRe, zIm, i, 0, n, phaseRe, phaseIm)
    }

    val values = DoubleArray(2 * n)
    val negligible = SAFE_MIN * (n / ULP)
    val maxSweeps = 30 * max(10, n)
    for (i in n - 1 downTo 0) {
        var l = 0
        var sweep = 0
        while (true) {
            l = splitRow(re, im, l, i, negligible)
            if (l > 0) {
                re[l][l - 1] = 0.0
                im[l][l - 1] = 0.0
            }
            if (l == i) break
            if (++sweep > maxSweeps) {
                throw ArithmeticException(
                    "The QR algorithm did not converge: ${i + 1} of $n eigenvalues were not found in $maxSweeps sweeps."
                )
            }
            val shift = shift(re, im, l, i, sweep)
            qrSweep(re, im, zRe, zIm, l, i, shift.re, shift.im)
        }
        values[2 * i] = re[i][i]
        values[2 * i + 1] = im[i][i]
    }
    return values
}

/**
 * The last row `k` in `l + 1..i` whose subdiagonal element `h[k, k - 1]` is negligible, by the criterion of Ahues
 * and Tisseur, or [l] if there is none.
 */
private fun splitRow(re: Array<DoubleArray>, im: Array<DoubleArray>, l: Int, i: Int, negligible: Double): Int {
    for (k in i downTo l + 1) {
        val below = abs(re[k][k - 1]) + abs(im[k][k - 1])
        if (below <= negligible) return k
        val last = abs(re[k][k]) + abs(im[k][k])
        var neighbours = abs(re[k - 1][k - 1]) + abs(im[k - 1][k - 1]) + last
        if (neighbours == 0.0) {
            if (k >= 2) neighbours += abs(re[k - 1][k - 2])
            if (k + 1 < re.size) neighbours += abs(re[k + 1][k])
        }
        if (abs(re[k][k - 1]) <= ULP * neighbours) {
            val above = abs(re[k - 1][k]) + abs(im[k - 1][k])
            val difference = abs(re[k - 1][k - 1] - re[k][k]) + abs(im[k - 1][k - 1] - im[k][k])
            val ab = max(below, above)
            val ba = min(below, above)
            val aa = max(last, difference)
            val bb = min(last, difference)
            val s = aa + ab
            if (ba * (ab / s) <= max(negligible, ULP * (bb * (aa / s)))) return k
        }
    }
    return l
}

/**
 * The shift of the given [sweep] for the block `l..i`: Wilkinson's, the eigenvalue of the trailing 2×2 block that
 * is closer to `h[i, i]`, and an exceptional one on every tenth sweep without a new eigenvalue.
 */
private fun shift(re: Array<DoubleArray>, im: Array<DoubleArray>, l: Int, i: Int, sweep: Int): ComplexDouble {
    val last = ComplexDouble(re[i][i], im[i][i])
    if (sweep % 20 == 0) return last + 0.75 * abs(re[i][i - 1])
    if (sweep % 10 == 0) return ComplexDouble(re[l][l], im[l][l]) + 0.75 * abs(re[l + 1][l])

    val u = sqrt(ComplexDouble(re[i - 1][i], im[i - 1][i])) * sqrt(ComplexDouble(re[i][i - 1], im[i][i - 1]))
    val uNorm = abs(u.re) + abs(u.im)
    if (uNorm == 0.0) return last
    val x = (ComplexDouble(re[i - 1][i - 1], im[i - 1][i - 1]) - last) * 0.5
    val xNorm = abs(x.re) + abs(x.im)
    val s = max(uNorm, xNorm)
    var y = sqrt((x / s) * (x / s) + (u / s) * (u / s)) * s
    if (xNorm > 0.0 && (x.re / xNorm) * y.re + (x.im / xNorm) * y.im < 0.0) y = -y
    return last - u * (u / (x + y))
}

/**
 * One QR sweep with the shift [shiftRe] + i·[shiftIm] over the block `l..i`. Without z it transforms the block
 * alone, with z the rows and the columns of the whole h that cross the block.
 */
private fun qrSweep(
    re: Array<DoubleArray>, im: Array<DoubleArray>, zRe: Array<DoubleArray>?, zIm: Array<DoubleArray>?,
    l: Int, i: Int, shiftRe: Double, shiftIm: Double
) {
    val schur = zRe != null && zIm != null
    val first = if (schur) 0 else l
    val last = if (schur) re.size - 1 else i

    // The sweep starts at the last row m above which two small subdiagonal elements in a row cut the block;
    // (v1, v2) is the first column of (h - shift·I) there, scaled.
    var m = i - 1
    var v1Re: Double
    var v1Im: Double
    var v2Re: Double
    var v2Im = 0.0
    while (true) {
        val shiftedRe = re[m][m] - shiftRe
        val shiftedIm = im[m][m] - shiftIm
        val below = re[m + 1][m]
        val scale = abs(shiftedRe) + abs(shiftedIm) + abs(below)
        v1Re = shiftedRe / scale
        v1Im = shiftedIm / scale
        v2Re = below / scale
        if (m == l) break
        val neighbours = abs(re[m][m]) + abs(im[m][m]) + abs(re[m + 1][m + 1]) + abs(im[m + 1][m + 1])
        if (abs(re[m][m - 1]) * abs(v2Re) <= ULP * ((abs(v1Re) + abs(v1Im)) * neighbours)) break
        m--
    }

    for (k in m until i) {
        // The reflector G = I - t1·v·vᴴ, v = (1, v2), with Gᴴ·(v1, v2) = (beta, 0): it starts the bulge in row m
        // and moves it one row down in each row after.
        if (k > m) {
            v1Re = re[k][k - 1]
            v1Im = im[k][k - 1]
            v2Re = re[k + 1][k - 1]
            v2Im = im[k + 1][k - 1]
        }
        var t1Re = 0.0
        var t1Im = 0.0
        val tail = hypot(v2Re, v2Im)
        if (tail != 0.0 || v1Im != 0.0) {
            val beta = -hypot(hypot(v1Re, v1Im), tail).withSign(v1Re)
            t1Re = (beta - v1Re) / beta
            t1Im = -v1Im / beta
            val ratio = v1Im / (v1Re - beta)
            val denominator = v1Re - beta + v1Im * ratio
            val x = (v2Re + v2Im * ratio) / denominator
            v2Im = (v2Im - v2Re * ratio) / denominator
            v2Re = x
            v1Re = beta
            v1Im = 0.0
        }
        if (k > m) {
            re[k][k - 1] = v1Re
            im[k][k - 1] = v1Im
            re[k + 1][k - 1] = 0.0
            im[k + 1][k - 1] = 0.0
        }
        val t2 = t1Re * v2Re - t1Im * v2Im

        // Gᴴ·h on the rows k and k + 1
        val upperRe = re[k]
        val upperIm = im[k]
        val lowerRe = re[k + 1]
        val lowerIm = im[k + 1]
        for (j in k..last) {
            val xRe = upperRe[j]
            val xIm = upperIm[j]
            val yRe = lowerRe[j]
            val yIm = lowerIm[j]
            val sumRe = t1Re * xRe + t1Im * xIm + t2 * yRe
            val sumIm = t1Re * xIm - t1Im * xRe + t2 * yIm
            upperRe[j] = xRe - sumRe
            upperIm[j] = xIm - sumIm
            lowerRe[j] = yRe - (sumRe * v2Re - sumIm * v2Im)
            lowerIm[j] = yIm - (sumRe * v2Im + sumIm * v2Re)
        }
        // h·G and z·G on the columns k and k + 1
        reflectColumns(re, im, first, min(k + 2, i), k, t1Re, t1Im, t2, v2Re, v2Im)
        if (schur) reflectColumns(zRe, zIm, 0, zRe.size - 1, k, t1Re, t1Im, t2, v2Re, v2Im)

        if (k == m && m > l) {
            // A sweep that starts below row l leaves h[m, m - 1] complex: a diagonal similarity makes it real.
            val norm = hypot(1.0 - t1Re, t1Im)
            val phaseRe = (1.0 - t1Re) / norm
            val phaseIm = -t1Im / norm
            scale(re, im, m + 1, m, phaseRe, -phaseIm)
            if (m + 2 <= i) scale(re, im, m + 2, m + 1, phaseRe, phaseIm)
            for (j in m..i) {
                if (j == m + 1) continue
                scaleRow(re, im, j, j + 1, last + 1, phaseRe, phaseIm)
                scaleColumn(re, im, j, first, j, phaseRe, -phaseIm)
                if (schur) scaleColumn(zRe, zIm, j, 0, zRe.size, phaseRe, -phaseIm)
            }
        }
    }

    if (im[i][i - 1] != 0.0) {
        val norm = hypot(re[i][i - 1], im[i][i - 1])
        val phaseRe = re[i][i - 1] / norm
        val phaseIm = im[i][i - 1] / norm
        re[i][i - 1] = norm
        im[i][i - 1] = 0.0
        scaleRow(re, im, i, i + 1, last + 1, phaseRe, -phaseIm)
        scaleColumn(re, im, i, first, i, phaseRe, phaseIm)
        if (schur) scaleColumn(zRe, zIm, i, 0, zRe.size, phaseRe, phaseIm)
    }
}

/**
 * Multiplies the rows [from]..[to] of the matrix by the reflector G = I - t1·v·vᴴ, v = (1, v2), of the columns [k]
 * and [k] + 1 from the right; [t2] is t1·v2.
 */
private fun reflectColumns(
    re: Array<DoubleArray>, im: Array<DoubleArray>, from: Int, to: Int, k: Int,
    t1Re: Double, t1Im: Double, t2: Double, v2Re: Double, v2Im: Double
) {
    for (j in from..to) {
        val rowRe = re[j]
        val rowIm = im[j]
        val sumRe = t1Re * rowRe[k] - t1Im * rowIm[k] + t2 * rowRe[k + 1]
        val sumIm = t1Re * rowIm[k] + t1Im * rowRe[k] + t2 * rowIm[k + 1]
        rowRe[k] -= sumRe
        rowIm[k] -= sumIm
        rowRe[k + 1] -= sumRe * v2Re + sumIm * v2Im
        rowIm[k + 1] -= sumIm * v2Re - sumRe * v2Im
    }
}

/** Multiplies `h[row, column]` by [factorRe] + i·[factorIm]. */
private fun scale(
    re: Array<DoubleArray>, im: Array<DoubleArray>, row: Int, column: Int, factorRe: Double, factorIm: Double
) {
    val x = re[row][column]
    val y = im[row][column]
    re[row][column] = x * factorRe - y * factorIm
    im[row][column] = x * factorIm + y * factorRe
}

private fun scaleRow(
    re: Array<DoubleArray>, im: Array<DoubleArray>, row: Int, from: Int, until: Int, factorRe: Double, factorIm: Double
) {
    for (column in from until until) scale(re, im, row, column, factorRe, factorIm)
}

private fun scaleColumn(
    re: Array<DoubleArray>, im: Array<DoubleArray>, column: Int, from: Int, until: Int,
    factorRe: Double, factorIm: Double
) {
    for (row in from until until) scale(re, im, row, column, factorRe, factorIm)
}

/** The square root with a non-negative real part. */
private fun sqrt(z: ComplexDouble): ComplexDouble {
    if (z.re == 0.0 && z.im == 0.0) return ComplexDouble.zero
    val t = sqrt((abs(z.re) + hypot(z.re, z.im)) / 2)
    return if (z.re >= 0.0) ComplexDouble(t, z.im / (2 * t)) else ComplexDouble(abs(z.im) / (2 * t), t.withSign(z.im))
}
