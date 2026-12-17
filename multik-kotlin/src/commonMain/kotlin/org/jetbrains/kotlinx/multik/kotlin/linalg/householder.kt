package org.jetbrains.kotlinx.multik.kotlin.linalg

import kotlin.math.hypot
import kotlin.math.withSign

/*
 * Elementary reflectors H = I - tau·v·vᴴ, made and applied as LAPACK's `larfg` and `larf` do. The vector v of a
 * reflector lies in a column of the matrix from some row down; its first element is 1 and is not stored.
 */

/**
 * Makes the reflector that turns the part x of column [column] of [a] from row [from] down into (beta, 0, …, 0):
 * replaces x with beta followed by the rest of v and returns tau. H = I, tau = 0, for an x that is zero below its
 * first element. [buffer] has room for a column.
 */
internal fun reflector(a: Array<FloatArray>, column: Int, from: Int, buffer: FloatArray): Float {
    for (i in from + 1 until a.size) buffer[i] = a[i][column]
    val tail = euclideanNorm(buffer, from + 1, a.size)
    if (tail == 0.0) return 0f
    val alpha = a[from][column]
    val beta = -hypot(alpha.toDouble(), tail).withSign(alpha.toDouble()).toFloat()
    val scale = alpha - beta
    for (i in from + 1 until a.size) a[i][column] = buffer[i] / scale
    a[from][column] = beta
    return (beta - alpha) / beta
}

/** @see reflector */
internal fun reflector(a: Array<DoubleArray>, column: Int, from: Int, buffer: DoubleArray): Double {
    for (i in from + 1 until a.size) buffer[i] = a[i][column]
    val tail = euclideanNorm(buffer, from + 1, a.size)
    if (tail == 0.0) return 0.0
    val alpha = a[from][column]
    val beta = -hypot(alpha, tail).withSign(alpha)
    val scale = alpha - beta
    for (i in from + 1 until a.size) a[i][column] = buffer[i] / scale
    a[from][column] = beta
    return (beta - alpha) / beta
}

/**
 * Multiplies the columns [fromColumn] until [untilColumn] of the rows [from] and below of [a] by H = I - [tau]·v·vᵀ
 * from the left; v lies in column [column] from row [from] down. [work] has room for a row.
 */
internal fun applyReflector(
    a: Array<FloatArray>, column: Int, from: Int, tau: Float, fromColumn: Int, untilColumn: Int, work: FloatArray
) {
    if (tau == 0f) return
    work.fill(0f, fromColumn, untilColumn)
    for (i in from until a.size) {
        val v = if (i == from) 1f else a[i][column]
        addScaledRow(work, a[i], v, fromColumn, untilColumn)
    }
    for (i in from until a.size) {
        val v = if (i == from) 1f else a[i][column]
        addScaledRow(a[i], work, -tau * v, fromColumn, untilColumn)
    }
}

/** @see applyReflector */
internal fun applyReflector(
    a: Array<DoubleArray>, column: Int, from: Int, tau: Double, fromColumn: Int, untilColumn: Int, work: DoubleArray
) {
    if (tau == 0.0) return
    work.fill(0.0, fromColumn, untilColumn)
    for (i in from until a.size) {
        val v = if (i == from) 1.0 else a[i][column]
        addScaledRow(work, a[i], v, fromColumn, untilColumn)
    }
    for (i in from until a.size) {
        val v = if (i == from) 1.0 else a[i][column]
        addScaledRow(a[i], work, -tau * v, fromColumn, untilColumn)
    }
}

/**
 * [reflector] for a complex matrix, the real parts of its rows in [re] and the imaginary parts in [im]: Hᴴ turns x
 * into (beta, 0, …, 0) with a real beta, and the real and the imaginary part of tau go to [tau]. H = I, tau = 0, only
 * for an x that is zero below a real first element. [buffer] has room for two columns.
 */
internal fun reflectorComplex(
    re: Array<FloatArray>, im: Array<FloatArray>, column: Int, from: Int, buffer: FloatArray, tau: FloatArray
) {
    val count = re.size - from - 1
    for (i in 0 until count) {
        buffer[i] = re[from + 1 + i][column]
        buffer[count + i] = im[from + 1 + i][column]
    }
    val tail = euclideanNorm(buffer, 0, 2 * count)
    val alphaRe = re[from][column]
    val alphaIm = im[from][column]
    tau[0] = 0f
    tau[1] = 0f
    if (tail == 0.0 && alphaIm == 0f) return
    val alphaNorm = hypot(alphaRe.toDouble(), alphaIm.toDouble())
    val beta = -hypot(alphaNorm, tail).withSign(alphaRe.toDouble()).toFloat()
    tau[0] = (beta - alphaRe) / beta
    tau[1] = -alphaIm / beta
    // v = x / (alpha - beta) by Smith's formula: |re(alpha - beta)| >= |im(alpha - beta)|
    val ratio = alphaIm / (alphaRe - beta)
    val denominator = alphaRe - beta + alphaIm * ratio
    for (i in from + 1 until re.size) {
        val x = re[i][column]
        val y = im[i][column]
        re[i][column] = (x + y * ratio) / denominator
        im[i][column] = (y - x * ratio) / denominator
    }
    re[from][column] = beta
    im[from][column] = 0f
}

/** @see reflectorComplex */
internal fun reflectorComplex(
    re: Array<DoubleArray>, im: Array<DoubleArray>, column: Int, from: Int, buffer: DoubleArray, tau: DoubleArray
) {
    val count = re.size - from - 1
    for (i in 0 until count) {
        buffer[i] = re[from + 1 + i][column]
        buffer[count + i] = im[from + 1 + i][column]
    }
    val tail = euclideanNorm(buffer, 0, 2 * count)
    val alphaRe = re[from][column]
    val alphaIm = im[from][column]
    tau[0] = 0.0
    tau[1] = 0.0
    if (tail == 0.0 && alphaIm == 0.0) return
    val beta = -hypot(hypot(alphaRe, alphaIm), tail).withSign(alphaRe)
    tau[0] = (beta - alphaRe) / beta
    tau[1] = -alphaIm / beta
    // v = x / (alpha - beta) by Smith's formula: |re(alpha - beta)| >= |im(alpha - beta)|
    val ratio = alphaIm / (alphaRe - beta)
    val denominator = alphaRe - beta + alphaIm * ratio
    for (i in from + 1 until re.size) {
        val x = re[i][column]
        val y = im[i][column]
        re[i][column] = (x + y * ratio) / denominator
        im[i][column] = (y - x * ratio) / denominator
    }
    re[from][column] = beta
    im[from][column] = 0.0
}

/**
 * [applyReflector] for a complex matrix and H = I - tau·v·vᴴ with tau = [tauRe] + i·[tauIm].
 */
internal fun applyReflectorComplex(
    re: Array<FloatArray>, im: Array<FloatArray>, column: Int, from: Int, tauRe: Float, tauIm: Float,
    fromColumn: Int, untilColumn: Int, workRe: FloatArray, workIm: FloatArray
) {
    if (tauRe == 0f && tauIm == 0f) return
    workRe.fill(0f, fromColumn, untilColumn)
    workIm.fill(0f, fromColumn, untilColumn)
    for (i in from until re.size) {
        val vRe = if (i == from) 1f else re[i][column]
        val vIm = if (i == from) 0f else im[i][column]
        addScaledRow(workRe, workIm, re[i], im[i], vRe, -vIm, fromColumn, untilColumn)
    }
    for (i in from until re.size) {
        val vRe = if (i == from) 1f else re[i][column]
        val vIm = if (i == from) 0f else im[i][column]
        val factorRe = tauRe * vRe - tauIm * vIm
        val factorIm = tauRe * vIm + tauIm * vRe
        addScaledRow(re[i], im[i], workRe, workIm, -factorRe, -factorIm, fromColumn, untilColumn)
    }
}

/** @see applyReflectorComplex */
internal fun applyReflectorComplex(
    re: Array<DoubleArray>, im: Array<DoubleArray>, column: Int, from: Int, tauRe: Double, tauIm: Double,
    fromColumn: Int, untilColumn: Int, workRe: DoubleArray, workIm: DoubleArray
) {
    if (tauRe == 0.0 && tauIm == 0.0) return
    workRe.fill(0.0, fromColumn, untilColumn)
    workIm.fill(0.0, fromColumn, untilColumn)
    for (i in from until re.size) {
        val vRe = if (i == from) 1.0 else re[i][column]
        val vIm = if (i == from) 0.0 else im[i][column]
        addScaledRow(workRe, workIm, re[i], im[i], vRe, -vIm, fromColumn, untilColumn)
    }
    for (i in from until re.size) {
        val vRe = if (i == from) 1.0 else re[i][column]
        val vIm = if (i == from) 0.0 else im[i][column]
        val factorRe = tauRe * vRe - tauIm * vIm
        val factorIm = tauRe * vIm + tauIm * vRe
        addScaledRow(re[i], im[i], workRe, workIm, -factorRe, -factorIm, fromColumn, untilColumn)
    }
}
