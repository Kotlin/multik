package org.jetbrains.kotlinx.multik_kotlin.math

import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.kotlin.math.KEMath
import org.jetbrains.kotlinx.multik.kotlin.math.KEMathEx
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.times
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class KEMathTest {

    @Test
    fun test_of_argMax_function_Double() {
        val ndarray1 = mk.ndarray(mk[0.008830892, 0.7638366187, -0.0401326368965, -0.269757419187])
        val ndarray2 = mk.ndarray(mk[0.0088308926050, 0.763836618743, Double.NaN, -0.2697574191872])

        assertEquals(1, mk.math.argMax(ndarray1))
        assertEquals(2, mk.math.argMax(ndarray2))
    }

    @Test
    fun test_of_argMax_function_with_axis() {
        val ndarray = mk.ndarray(mk[mk[mk[50, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[0, 2], mk[2, 2]])
        val expectedWith1And2Axes = mk.ndarray(mk[mk[0, 1], mk[1, 1], mk[1, 1]])

        assertEquals(expectedWith0Axis, mk.math.argMaxD3(ndarray, axis = 0))
        assertEquals(expectedWith1And2Axes, mk.math.argMaxD3(ndarray, axis = 1))
        assertEquals(expectedWith1And2Axes, mk.math.argMaxD3(ndarray, axis = 2))
    }

    @Test
    fun test_of_argMin_function_with_axis() {
        val ndarray = mk.ndarray(mk[mk[mk[50, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[1, 0], mk[0, 0]])
        val expectedWith1And2Axes = mk.ndarray(mk[mk[1, 0], mk[0, 0], mk[0, 0]])

        assertEquals(expectedWith0Axis, mk.math.argMinD3(ndarray, axis = 0))
        assertEquals(expectedWith1And2Axes, mk.math.argMinD3(ndarray, axis = 1))
        assertEquals(expectedWith1And2Axes, mk.math.argMinD3(ndarray, axis = 2))
    }

    @Test
    fun test_of_max_function_with_axis() {
        val ndarray = mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[7, 9], mk[10, 11]])
        val expectedWith1Axis = mk.ndarray(mk[mk[1, 4], mk[6, 8], mk[10, 11]])
        val expectedWith2Axis = mk.ndarray(mk[mk[3, 4], mk[5, 8], mk[9, 11]])

        assertEquals(expectedWith0Axis, mk.math.max(ndarray, axis = 0))
        assertEquals(expectedWith1Axis, mk.math.max(ndarray, axis = 1))
        assertEquals(expectedWith2Axis, mk.math.max(ndarray, axis = 2))
    }

    @Test
    fun test_of_min_function_with_axis() {
        val ndarray = mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[0, 3], mk[1, 4]])
        val expectedWith1Axis = mk.ndarray(mk[mk[0, 3], mk[2, 5], mk[7, 9]])
        val expectedWith2Axis = mk.ndarray(mk[mk[0, 1], mk[2, 6], mk[7, 10]])

        assertEquals(expectedWith0Axis, mk.math.min(ndarray, axis = 0))
        assertEquals(expectedWith1Axis, mk.math.min(ndarray, axis = 1))
        assertEquals(expectedWith2Axis, mk.math.min(ndarray, axis = 2))
    }

    @Test
    fun test_of_sum_function_with_axis_on_flat_ndarray() {
        val ndarray = mk.ndarray(mk[0, 3, 1, 4])
        assertFailsWith<IllegalArgumentException> { KEMath.sum<Int, D1, D1>(ndarray, 0) }
    }

    @Test
    fun test_of_sum_function_with_axis_on_2d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[0, 3], mk[1, 4]])

        val expectedWith0Axis = mk.ndarray(mk[1, 7])
        assertEquals(expectedWith0Axis, KEMath.sumD2(ndarray, 0))

        val expectedWith1Axis = mk.ndarray(mk[3, 5])
        assertEquals(expectedWith1Axis, KEMath.sumD2(ndarray, 1))
    }

    @Test
    fun test_of_sum_function_with_axis_on_3d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[9, 17], mk[17, 23]])
        val expectedWith1Axis = mk.ndarray(mk[mk[1, 7], mk[8, 13], mk[17, 20]])
        val expectedWith2Axis = mk.ndarray(mk[mk[3, 5], mk[7, 14], mk[16, 21]])

        assertEquals(expectedWith0Axis, mk.math.sumD3(ndarray, axis = 0))
        assertEquals(expectedWith1Axis, mk.math.sumD3(ndarray, axis = 1))
        assertEquals(expectedWith2Axis, mk.math.sumD3(ndarray, axis = 2))
    }

    @Test
    fun test_of_sum_function_with_third_axis_on_2d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[0, 3], mk[1, 4]])
        assertFailsWith<IllegalArgumentException> { KEMath.sumD2(ndarray, 2) }
    }

    @Test
    fun test_of_cumSum_function_with_axis_on_3d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis =
            mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 8], mk[7, 12]], mk[mk[9, 17], mk[17, 23]]])
        val expectedWith1Axis =
            mk.ndarray(mk[mk[mk[0, 3], mk[1, 7]], mk[mk[2, 5], mk[8, 13]], mk[mk[7, 9], mk[17, 20]]])
        val expectedWith2Axis =
            mk.ndarray(mk[mk[mk[0, 3], mk[1, 5]], mk[mk[2, 7], mk[6, 14]], mk[mk[7, 16], mk[10, 21]]])


        assertEquals(expectedWith0Axis, mk.math.cumSum(ndarray, axis = 0))
        assertEquals(expectedWith1Axis, mk.math.cumSum(ndarray, axis = 1))
        assertEquals(expectedWith2Axis, mk.math.cumSum(ndarray, axis = 2))
    }

    @Test
    fun testCumSumWithoutAxis() {
        assertEquals(mk.ndarray(mk[1, 3, 6, 10]), mk.math.cumSum(mk.ndarray(mk[mk[1, 2], mk[3, 4]])))
    }

    @Test
    fun testCumSumKeepsLongPrecision() {
        val big = 1L shl 53
        checkCumSum(listOf(big, 1L, 1L), listOf(big, big + 1L, big + 2L))
    }

    @Test
    fun testCumSumWrapsOnIntegerOverflow() {
        checkCumSum(
            listOf(Byte.MAX_VALUE, Byte.MAX_VALUE, Byte.MIN_VALUE),
            listOf(Byte.MAX_VALUE, (-2).toByte(), (Byte.MAX_VALUE - 1).toByte())
        )
        checkCumSum(
            listOf(Short.MAX_VALUE, Short.MAX_VALUE, Short.MIN_VALUE),
            listOf(Short.MAX_VALUE, (-2).toShort(), (Short.MAX_VALUE - 1).toShort())
        )
        checkCumSum(listOf(Int.MAX_VALUE, Int.MAX_VALUE, Int.MIN_VALUE), listOf(Int.MAX_VALUE, -2, Int.MAX_VALUE - 1))
        checkCumSum(
            listOf(Long.MAX_VALUE, Long.MAX_VALUE, Long.MIN_VALUE),
            listOf(Long.MAX_VALUE, -2L, Long.MAX_VALUE - 1L)
        )
    }

    @Test
    fun testCumSumCompensatesRounding() {
        checkCumSum(listOf(1e16f, 1f, 1f, -1e16f), listOf(1e16f, 1e16f, 1e16f, 2f))
        checkCumSum(listOf(1e16, 1.0, 1.0, -1e16), listOf(1e16, 1e16, 1e16 + 2.0, 2.0))
    }

    private inline fun <reified T : Number> checkCumSum(values: List<T>, expected: List<T>) {
        val view = mk.ndarray(expected.zip(values) { sum, value -> listOf(sum, value) })[0..values.lastIndex, 1]

        assertEquals(mk.ndarray(expected), KEMath.cumSum(mk.ndarray(values)))
        assertEquals(mk.ndarray(expected), KEMath.cumSum(view))
    }

    @Test
    fun testSumAndCumSumAlongAnAxisWhenAnotherAxisIsEmpty() {
        val a = mk.zeros<Int>(2, 0)

        assertContentEquals(intArrayOf(0), mk.math.sumD2(a, axis = 0).shape)
        assertContentEquals(intArrayOf(2, 0), mk.math.cumSum(a, axis = 0).shape)
    }

    @Test
    fun test_multiplication_of_complex_2d_ndarray() {
        val result = ComplexFloat(-2) * mk.identity(3)
        assertEquals(ComplexFloat(-2), result[0, 0])
    }

    @Test
    fun testLogOfComplexFloat() {
        val a = mk.ndarray(
            mk[ComplexFloat(3f, 4f), ComplexFloat(1f, -1f), ComplexFloat(1e20f, 1e20f), ComplexFloat(1f, 1e-3f)]
        )
        val log = KEMathEx.logCF(a)
        assertClose(ComplexFloat(1.6094379f, 0.9272952f), log[0])
        assertClose(ComplexFloat(0.3465736f, -0.7853982f), log[1])
        assertClose(ComplexFloat(46.398277f, 0.7853982f), log[2])
        assertEquals(4.999998e-7f, log[3].re, 1e-12f)
    }

    @Test
    fun testLogOfComplexDouble() {
        val a = mk.ndarray(mk[ComplexDouble(3.0, 4.0), ComplexDouble(1.0, -1.0), ComplexDouble(1e200, 1e200)])
        val log = KEMathEx.logCD(a)
        assertClose(ComplexDouble(1.6094379124341003, 0.9272952180016122), log[0])
        assertClose(ComplexDouble(0.34657359027997264, -0.7853981633974483), log[1])
        assertClose(ComplexDouble(460.8635921890891, 0.7853981633974483), log[2])
    }

    @Test
    fun testCosOfComplexFloat() {
        val cos = KEMathEx.cosCF(mk.ndarray(mk[ComplexFloat(1f, 1f), ComplexFloat(3f, 4f)]))
        assertClose(ComplexFloat(0.83373f, -0.9888977f), cos[0])
        assertClose(ComplexFloat(-27.034946f, -3.8511534f), cos[1])
    }

    @Test
    fun testCosOfComplexDouble() {
        val cos = KEMathEx.cosCD(mk.ndarray(mk[ComplexDouble(1.0, 1.0), ComplexDouble(3.0, 4.0)]))
        assertClose(ComplexDouble(0.833730025131149, -0.9888977057628651), cos[0])
        assertClose(ComplexDouble(-27.034945603074224, -3.8511533348117775), cos[1])
    }

    private fun assertClose(expected: ComplexFloat, actual: ComplexFloat) {
        assertEquals(expected.re, actual.re, 1e-5f)
        assertEquals(expected.im, actual.im, 1e-5f)
    }

    private fun assertClose(expected: ComplexDouble, actual: ComplexDouble) {
        assertEquals(expected.re, actual.re, 1e-12)
        assertEquals(expected.im, actual.im, 1e-12)
    }
}
