package org.jetbrains.kotlinx.multik_kotlin.linAlg

import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import kotlin.math.min
import kotlin.test.assertContentEquals
import kotlin.test.assertTrue

/** Checks that [qr] returns the reduced decomposition of a tall, a wide and a square [matrix]. */
internal fun <T> assertReducedQr(
    matrix: (m: Int, n: Int) -> D2Array<T>,
    tolerance: Double,
    qr: (MultiArray<T, D2>) -> Pair<MultiArray<*, D2>, MultiArray<*, D2>>,
) {
    for ((m, n) in listOf(5 to 3, 3 to 5, 4 to 4)) {
        val a = matrix(m, n)
        val (q, r) = qr(a)
        assertReducedQr("${m}x$n", a, q, r, tolerance)
    }
}

/**
 * The reduced QR of an m×n matrix A, k = min(m, n): Q is m×k with orthonormal columns,
 * R is k×n with exact zeros below the diagonal, and QR = A. The elements of A are of the order of [scale].
 */
internal fun assertReducedQr(
    case: String, a: MultiArray<*, D2>, q: MultiArray<*, D2>, r: MultiArray<*, D2>, tolerance: Double,
    scale: Double = 1.0
) {
    val (m, n) = a.shape
    val k = min(m, n)
    assertContentEquals(intArrayOf(m, k), q.shape, "$case: shape of Q")
    assertContentEquals(intArrayOf(k, n), r.shape, "$case: shape of R")

    val qRows = q.rows()
    val rRows = r.rows()
    for (i in 0 until k) for (j in 0 until i) {
        val x = rRows[i][j]
        assertTrue(x.re == 0.0 && x.im == 0.0, "$case: R[$i, $j] = $x is below the diagonal")
    }
    val error = maxDifference(qRows * (rRows / scale), a.rows() / scale)
    assertTrue(error <= tolerance, "$case: max |QR - A| = $error")
    val orthogonality = maxDifference(qRows.conjugateTranspose() * qRows, identityRows(k))
    assertTrue(orthogonality <= tolerance, "$case: max |Q^H Q - I| = $orthogonality")
}
