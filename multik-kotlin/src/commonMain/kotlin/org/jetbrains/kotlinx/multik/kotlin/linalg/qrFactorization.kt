@file:Suppress("DuplicatedCode")

package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.complex.toComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.toComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.set
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt

/** Reduced QR of an m×n matrix: Q is m×k with orthonormal columns and R is k×n, where k = min(m, n). */
internal fun qrDouble(mat: MultiArray<Double, D2>): Pair<D2Array<Double>, D2Array<Double>> {
    val (m, n) = mat.shape
    val k = min(m, n)
    val a = mat.deepCopy() as D2Array<Double>
    val reflectors = ArrayList<Pair<Double, D1Array<Double>>>(k)
    for (i in 0 until k) {
        val (tau, v) = householderTransformDouble(a[i until m, i until n] as D2Array<Double>)
        val applied = applyHouseholderDouble(a[i until m, i until n] as D2Array<Double>, tau, v)
        for (d0 in i until m) {
            for (d1 in i until n) {
                a[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
        reflectors.add(tau to v)
    }

    val q = mk.zeros<Double>(m, k)
    for (i in 0 until k) q[i, i] = 1.0
    for (i in k - 1 downTo 0) {
        val (tau, v) = reflectors[i]
        val applied = applyHouseholderDouble(q[i until m, i until k] as D2Array<Double>, tau, v)
        for (d0 in i until m) {
            for (d1 in i until k) {
                q[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
    }
    return Pair(q, upperTrapezoid(a, k))
}

/** Reduced QR of an m×n matrix: Q is m×k with orthonormal columns and R is k×n, where k = min(m, n). */
internal fun qrFloat(mat: MultiArray<Float, D2>): Pair<D2Array<Float>, D2Array<Float>> {
    val (m, n) = mat.shape
    val k = min(m, n)
    val a = mat.deepCopy() as D2Array<Float>
    val reflectors = ArrayList<Pair<Float, D1Array<Float>>>(k)
    for (i in 0 until k) {
        val (tau, v) = householderTransformFloat(a[i until m, i until n] as D2Array<Float>)
        val applied = applyHouseholderFloat(a[i until m, i until n] as D2Array<Float>, tau, v)
        for (d0 in i until m) {
            for (d1 in i until n) {
                a[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
        reflectors.add(tau to v)
    }

    val q = mk.zeros<Float>(m, k)
    for (i in 0 until k) q[i, i] = 1f
    for (i in k - 1 downTo 0) {
        val (tau, v) = reflectors[i]
        val applied = applyHouseholderFloat(q[i until m, i until k] as D2Array<Float>, tau, v)
        for (d0 in i until m) {
            for (d1 in i until k) {
                q[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
    }
    return Pair(q, upperTrapezoid(a, k))
}

/** Reduced QR of an m×n matrix: Q is m×k with orthonormal columns and R is k×n, where k = min(m, n). */
internal fun qrComplexFloat(mat: MultiArray<ComplexFloat, D2>): Pair<D2Array<ComplexFloat>, D2Array<ComplexFloat>> {
    val (m, n) = mat.shape
    val k = min(m, n)
    val a = mat.deepCopy() as D2Array<ComplexFloat>
    val reflectors = ArrayList<Pair<ComplexFloat, D1Array<ComplexFloat>>>(k)
    for (i in 0 until k) {
        val (tau, v) = householderTransformComplexFloat(a[i until m, i until n])
        val applied = applyHouseholderComplexFloat(a[i until m, i until n], tau, v)
        for (d0 in i until m) {
            for (d1 in i until n) {
                a[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
        reflectors.add(tau to v)
    }

    val q = mk.zeros<ComplexFloat>(m, k)
    for (i in 0 until k) q[i, i] = ComplexFloat.one
    for (i in k - 1 downTo 0) {
        val (tau, v) = reflectors[i]
        val applied = applyHouseholderComplexFloat(q[i until m, i until k], tau.conjugate(), v)
        for (d0 in i until m) {
            for (d1 in i until k) {
                q[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
    }
    return Pair(q, upperTrapezoid(a, k))
}

/** Reduced QR of an m×n matrix: Q is m×k with orthonormal columns and R is k×n, where k = min(m, n). */
internal fun qrComplexDouble(mat: MultiArray<ComplexDouble, D2>): Pair<D2Array<ComplexDouble>, D2Array<ComplexDouble>> {
    val (m, n) = mat.shape
    val k = min(m, n)
    val a = mat.deepCopy() as D2Array<ComplexDouble>
    val reflectors = ArrayList<Pair<ComplexDouble, D1Array<ComplexDouble>>>(k)
    for (i in 0 until k) {
        val (tau, v) = householderTransformComplexDouble(a[i until m, i until n])
        val applied = applyHouseholderComplexDouble(a[i until m, i until n], tau, v)
        for (d0 in i until m) {
            for (d1 in i until n) {
                a[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
        reflectors.add(tau to v)
    }

    val q = mk.zeros<ComplexDouble>(m, k)
    for (i in 0 until k) q[i, i] = ComplexDouble.one
    for (i in k - 1 downTo 0) {
        val (tau, v) = reflectors[i]
        val applied = applyHouseholderComplexDouble(q[i until m, i until k], tau.conjugate(), v)
        for (d0 in i until m) {
            for (d1 in i until k) {
                q[d0, d1] = applied[d0 - i, d1 - i]
            }
        }
    }
    return Pair(q, upperTrapezoid(a, k))
}

/** The first [k] rows of [a] with zeros below the diagonal. */
private fun <T> upperTrapezoid(a: D2Array<T>, k: Int): D2Array<T> {
    val n = a.shape[1]
    val r = mk.zeros<T, D2>(intArrayOf(k, n), a.dtype)
    for (i in 0 until k) {
        for (j in i until n) {
            r[i, j] = a[i, j]
        }
    }
    return r
}

internal fun householderTransformDouble(x: D2Array<Double>): Pair<Double, D1Array<Double>> {
    val alpha = x[0, 0]

    var xnorm = 0.0
    for (i in 1 until x.shape[0]) {
        xnorm += x[i, 0] * x[i, 0]
    }
    xnorm = sqrt(xnorm)

    val v = mk.zeros<Double>(x.shape[0])
    v[0] = 1.0
    if (xnorm == 0.0) {
        return Pair(0.0, v)
    }
    val beta = -(if (alpha >= 0) 1 else -1) * hypot(alpha, xnorm)
    val tau = (beta - alpha) / beta
    val alphaMinusBeta = alpha - beta
    for (i in 1 until v.size) {
        v[i] = x[i, 0] / alphaMinusBeta
    }
    return Pair(tau, v)
}

internal fun householderTransformFloat(x: D2Array<Float>): Pair<Float, D1Array<Float>> {
    val alpha = x[0, 0]

    var xnorm = 0f
    for (i in 1 until x.shape[0]) {
        xnorm += x[i, 0] * x[i, 0]
    }
    xnorm = sqrt(xnorm)

    val v = mk.zeros<Float>(x.shape[0])
    v[0] = 1f
    if (xnorm == 0f) {
        return Pair(0f, v)
    }
    val beta = -(if (alpha >= 0) 1 else -1) * hypot(alpha, xnorm)
    val tau = (beta - alpha) / beta
    val alphaMinusBeta = alpha - beta
    for (i in 1 until v.size) {
        v[i] = x[i, 0] / alphaMinusBeta
    }
    return Pair(tau, v)
}

internal fun householderTransformComplexFloat(x: MultiArray<ComplexFloat, D2>): Pair<ComplexFloat, D1Array<ComplexFloat>> {
    val alpha = x[0, 0]
//    val xnorm: Double = sqrt(x[1 until x.shape[0], 0].map { it * it }.sum())
    var xnorm = 0f
    for (i in 1 until x.shape[0]) {
        xnorm += (x[i, 0] * x[i, 0].conjugate()).abs()
    }
    xnorm = sqrt(xnorm)

    val v = mk.zeros<ComplexFloat>(x.shape[0])
    v[0] = ComplexFloat.one
    if (xnorm == 0f) {
        if (alpha.im == 0f) return Pair(ComplexFloat.zero, v)
        val beta = -(if (alpha.re >= 0) 1 else -1) * hypot(alpha.re, alpha.im)
        return Pair(ComplexFloat((beta - alpha.re) / beta, alpha.im / beta), v)
    }
    val beta = -(if (alpha.re >= 0) 1 else -1) * sqrt(alpha.re * alpha.re + alpha.im * alpha.im + xnorm * xnorm)
    val tau = (beta.toComplexFloat() - alpha) / beta.toComplexFloat()
    val coeff = ComplexFloat.one / (alpha - beta)
    for (i in 1 until v.size) {
        v[i] = x[i, 0] * coeff
    }
    return Pair(tau.conjugate(), v)
}

internal fun householderTransformComplexDouble(x: MultiArray<ComplexDouble, D2>): Pair<ComplexDouble, D1Array<ComplexDouble>> {
    val alpha = x[0, 0]
//    val xnorm: Double = sqrt(x[1 until x.shape[0], 0].map { it * it }.sum())
    var xnorm = 0.0
    for (i in 1 until x.shape[0]) {
        xnorm += (x[i, 0] * x[i, 0].conjugate()).abs()
    }
    xnorm = sqrt(xnorm)

    val v = mk.zeros<ComplexDouble>(x.shape[0])
    v[0] = ComplexDouble.one
    if (xnorm == 0.0) {
        if (alpha.im == 0.0) return Pair(ComplexDouble.zero, v)
        val beta = -(if (alpha.re >= 0) 1 else -1) * hypot(alpha.re, alpha.im)
        return Pair(ComplexDouble((beta - alpha.re) / beta, alpha.im / beta), v)
    }
    val beta = -(if (alpha.re >= 0) 1 else -1) * sqrt(alpha.re * alpha.re + alpha.im * alpha.im + xnorm * xnorm)
    val tau = (beta.toComplexDouble() - alpha) / beta.toComplexDouble()
    val coeff = ComplexDouble.one / (alpha - beta)
    for (i in 1 until v.size) {
        v[i] = x[i, 0] * coeff
    }
    return Pair(tau.conjugate(), v)
}

internal fun applyHouseholderDouble(x: D2Array<Double>, tau: Double, v: D1Array<Double>): D2Array<Double> {
    //x - tau * np.sum(v * x) * v
    val applied = x.deepCopy()

    for (columnNumber in 0 until x.shape[1]) {
        var scal = 0.0 // scal(x[:, columnNumber], v)
        for (i in 0 until v.size) {
            scal += v[i] * x[i, columnNumber]
        }
        for (i in 0 until v.size) {
            applied[i, columnNumber] -= tau * scal * v[i]
        }
    }
    return applied
}

internal fun applyHouseholderFloat(x: D2Array<Float>, tau: Float, v: D1Array<Float>): D2Array<Float> {
    //x - tau * np.sum(v * x) * v
    val applied = x.deepCopy()

    for (columnNumber in 0 until x.shape[1]) {
        var scal = 0f // scal(x[:, columnNumber], v)
        for (i in 0 until v.size) {
            scal += v[i] * x[i, columnNumber]
        }
        for (i in 0 until v.size) {
            applied[i, columnNumber] -= tau * scal * v[i]
        }
    }
    return applied
}

internal fun applyHouseholderComplexFloat(
    x: MultiArray<ComplexFloat, D2>, tau: ComplexFloat, v: MultiArray<ComplexFloat, D1>
): D2Array<ComplexFloat> {
    //x - tau * np.sum(v * x) * v
    val applied = x.deepCopy() as D2Array<ComplexFloat>

    for (columnNumber in 0 until x.shape[1]) {
        var scal = ComplexFloat.zero // scal(x[:, columnNumber], v)
        for (i in 0 until v.size) {
            scal += v[i].conjugate() * x[i, columnNumber]
        }
        for (i in 0 until v.size) {
            applied[i, columnNumber] -= tau * scal * v[i]
        }
    }
    return applied
}

// returns (Id - tau * v * v.H) * x
// v.H is Hermitian conjugation
internal fun applyHouseholderComplexDouble(
    x: MultiArray<ComplexDouble, D2>, tau: ComplexDouble, v: MultiArray<ComplexDouble, D1>
): D2Array<ComplexDouble> {
    //x - tau * np.sum(v * x) * v
    val applied = x.deepCopy() as D2Array<ComplexDouble>

    for (columnNumber in 0 until x.shape[1]) {
        var scal = ComplexDouble.zero // scal(x[:, columnNumber], v)
        for (i in 0 until v.size) {
            scal += v[i].conjugate() * x[i, columnNumber]
        }
        for (i in 0 until v.size) {
            applied[i, columnNumber] -= tau * scal * v[i]
        }
    }
    return applied
}
