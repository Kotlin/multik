package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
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
 * R is k×n with exact zeros below the diagonal, and QR = A. Products are computed here, not by an engine.
 */
private fun assertReducedQr(
    case: String, a: MultiArray<*, D2>, q: MultiArray<*, D2>, r: MultiArray<*, D2>, tolerance: Double
) {
    val (m, n) = a.shape
    val k = min(m, n)
    assertContentEquals(intArrayOf(m, k), q.shape, "$case: shape of Q")
    assertContentEquals(intArrayOf(k, n), r.shape, "$case: shape of R")

    val qe = q.elements()
    val re = r.elements()
    for (i in 0 until k) for (j in 0 until i) {
        assertTrue(re[i][j].re == 0.0 && re[i][j].im == 0.0, "$case: R[$i, $j] = ${re[i][j]} is below the diagonal")
    }
    val error = maxDifference(product(qe, re), a.elements())
    assertTrue(error <= tolerance, "$case: max |QR - A| = $error")
    val orthogonality = maxDifference(product(conjugateTranspose(qe), qe), identity(k))
    assertTrue(orthogonality <= tolerance, "$case: max |Q^H Q - I| = $orthogonality")
}

private fun MultiArray<*, D2>.elements(): List<List<ComplexDouble>> = List(shape[0]) { i ->
    List(shape[1]) { j ->
        when (val x = this[i, j]) {
            is ComplexDouble -> x
            is ComplexFloat -> ComplexDouble(x.re.toDouble(), x.im.toDouble())
            is Number -> ComplexDouble(x.toDouble(), 0.0)
            else -> error("Unexpected element $x")
        }
    }
}

private fun product(a: List<List<ComplexDouble>>, b: List<List<ComplexDouble>>): List<List<ComplexDouble>> =
    List(a.size) { i ->
        List(b[0].size) { j -> b.indices.fold(ComplexDouble.zero) { acc, l -> acc + a[i][l] * b[l][j] } }
    }

private fun conjugateTranspose(a: List<List<ComplexDouble>>): List<List<ComplexDouble>> =
    List(a[0].size) { j -> List(a.size) { i -> a[i][j].conjugate() } }

private fun identity(n: Int): List<List<ComplexDouble>> =
    List(n) { i -> List(n) { j -> if (i == j) ComplexDouble.one else ComplexDouble.zero } }

private fun maxDifference(a: List<List<ComplexDouble>>, b: List<List<ComplexDouble>>): Double =
    a.indices.maxOf { i -> a[i].indices.maxOf { j -> (a[i][j] - b[i][j]).abs() } }
