package org.jetbrains.kotlinx.multik.api.linalg

import org.jetbrains.kotlinx.multik.ndarray.complex.Complex
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import kotlin.jvm.JvmName

/**
 * Computes the reduced QR decomposition of a float matrix, preserving single precision.
 *
 * Decomposes [mat] such that **A = QR**, where **Q** has orthonormal columns and **R** is upper-triangular.
 * For an m × n matrix and k = min(m, n), Q is m × k and R is k × n.
 *
 * @param mat the input matrix (m × n).
 * @return a [Pair] of new float [D2Array]s (Q, R): Q is m × k, R is k × n.
 * @see [plu] for PLU decomposition.
 */
@JvmName("qrF")
public fun LinAlg.qr(mat: MultiArray<Float, D2>): Pair<D2Array<Float>, D2Array<Float>> = this.linAlgEx.qrF(mat)

/**
 * Computes the reduced QR decomposition of a numeric matrix in double precision.
 *
 * Decomposes [mat] such that **A = QR**, where **Q** has orthonormal columns and **R** is upper-triangular.
 * For an m × n matrix and k = min(m, n), Q is m × k and R is k × n.
 *
 * ```
 * val a = mk.ndarray(mk[mk[1.0, 2.0], mk[3.0, 4.0], mk[5.0, 6.0]])
 * val (q, r) = mk.linalg.qr(a)
 * // q: 3×2, Q^T * Q ≈ I
 * // r: 2×2, upper-triangular
 * // a ≈ q dot r
 * ```
 *
 * @param mat the input matrix (m × n).
 * @return a [Pair] of new double-precision [D2Array]s (Q, R): Q is m × k, R is k × n.
 * @see [plu] for PLU decomposition.
 */
@JvmName("qrD")
public fun <T : Number> LinAlg.qr(mat: MultiArray<T, D2>): Pair<D2Array<Double>, D2Array<Double>> = this.linAlgEx.qr(mat)

/**
 * Computes the reduced QR decomposition of a complex matrix.
 *
 * Decomposes [mat] such that **A = QR**, where **Q** has orthonormal columns (**Q^H * Q = I**) and **R** is
 * upper-triangular. For an m × n matrix and k = min(m, n), Q is m × k and R is k × n.
 *
 * @param mat the input matrix (m × n).
 * @return a [Pair] of new [D2Array]s (Q, R) of the input's complex type: Q is m × k, R is k × n.
 * @see [plu] for PLU decomposition.
 */
@JvmName("qrC")
public fun <T : Complex> LinAlg.qr(mat: MultiArray<T, D2>): Pair<D2Array<T>, D2Array<T>> = this.linAlgEx.qrC(mat)
