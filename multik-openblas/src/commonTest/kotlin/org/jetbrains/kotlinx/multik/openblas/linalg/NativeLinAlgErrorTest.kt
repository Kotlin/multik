package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.api.ExperimentalMultikApi
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.openblas.NativeTestBase
import kotlin.test.Test
import kotlin.test.assertFailsWith

/**
 * The exception types a failing decomposition throws are part of the engine contract: `multik-default`
 * chooses the engine at runtime, so `NativeEngine` and `KEEngine` must agree. The mirror of this class
 * is `KELinAlgErrorTest` in multik-kotlin.
 */
class NativeLinAlgErrorTest : NativeTestBase() {

    private val singular = mk.ndarray(mk[mk[1.0, 2.0], mk[2.0, 4.0]])
    private val withNaN = mk.ndarray(mk[mk[1.0, Double.NaN], mk[3.0, 4.0]])

    @Test
    fun testSolveOfASingularMatrixThrowsArithmeticException() {
        val b = mk.ndarray(mk[mk[1.0], mk[1.0]])
        assertFailsWith<ArithmeticException> { NativeLinAlgEx.solve(singular, b) }
    }

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun testSvdOfAMatrixWithNaNThrowsIllegalArgumentException() {
        assertFailsWith<IllegalArgumentException> { NativeLinAlgEx.svd(withNaN) }
    }

    @Test
    fun testEigOfAMatrixWithNaNThrowsIllegalArgumentException() {
        assertFailsWith<IllegalArgumentException> { NativeLinAlgEx.eig(withNaN) }
        assertFailsWith<IllegalArgumentException> { NativeLinAlgEx.eigVals(withNaN) }
    }

    @Test
    fun testInvOfASingularMatrixThrowsArithmeticException() {
        assertFailsWith<ArithmeticException> { NativeLinAlgEx.inv(singular) }
    }

    @Test
    fun testPowWithANegativeExponentThrowsIllegalArgumentException() {
        assertFailsWith<IllegalArgumentException> { NativeLinAlg.pow(singular, -1) }
    }

    @Test
    fun testMismatchedShapesThrowIllegalArgumentException() {
        val b = mk.ndarray(mk[1.0, 2.0, 3.0])
        assertFailsWith<IllegalArgumentException> { NativeLinAlgEx.solve(singular, b) }
        assertFailsWith<IllegalArgumentException> {
            NativeLinAlgEx.solve(mk.ndarray(mk[mk[1.0, 2.0, 3.0], mk[4.0, 5.0, 6.0]]), b)
        }
        assertFailsWith<IllegalArgumentException> { NativeLinAlgEx.dotVV(b, mk.ndarray(mk[1.0, 2.0])) }
    }
}
