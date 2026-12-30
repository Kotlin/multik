package org.jetbrains.kotlinx.multik.ndarray.complex

import org.jetbrains.kotlinx.multik.api.d2arrayIndices
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.stat.abs
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.sum
import kotlin.math.pow
import kotlin.math.ulp
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ComplexMultiArrayTest {

    @Test
    fun re_and_im_properties_returns_real_and_imaginary_portion_of_float_complex_number_array() {
        val complex = mk.d2arrayIndices(3, 3) { i, j -> ComplexFloat(i, j) }
        val real = complex.re
        val im = complex.im
        val expectedReal = mk.d2arrayIndices(3, 3) { i, _ -> i.toFloat() }
        val expectedIm = mk.d2arrayIndices(3, 3) { _, j -> j.toFloat() }

        assertEquals(complex.shape, real.shape)
        assertEquals(complex.shape, im.shape)
        assertEquals(expectedReal, real)
        assertEquals(expectedIm, im)
    }

    @Test
    fun re_and_im_properties_returns_real_and_imaginary_portion_of_double_complex_number_array() {
        val complex = mk.d2arrayIndices(3, 3) { i, j -> ComplexDouble(i, j) }
        val real = complex.re
        val im = complex.im
        val expectedReal = mk.d2arrayIndices(3, 3) { i, _ -> i.toDouble() }
        val expectedIm = mk.d2arrayIndices(3, 3) { _, j -> j.toDouble() }

        assertEquals(complex.shape, real.shape)
        assertEquals(complex.shape, im.shape)
        assertEquals(expectedReal, real)
        assertEquals(expectedIm, im)
    }

    @Test
    fun re_and_im_properties_work_for_empty_complex_double_arrays() {
        val complex = mk.ndarray(emptyList<ComplexDouble>())
        val real = complex.re
        val im = complex.im

        assertEquals(complex.shape, real.shape)
        assertEquals(complex.shape, im.shape)
        assertTrue(real.isEmpty())
        assertTrue(im.isEmpty())
    }

    @Test
    fun re_and_im_properties_work_for_empty_complex_float_arrays() {
        val complex = mk.ndarray(emptyList<ComplexFloat>())
        val real = complex.re
        val im = complex.im

        assertEquals(complex.shape, real.shape)
        assertEquals(complex.shape, im.shape)
        assertTrue(real.isEmpty())
        assertTrue(im.isEmpty())
    }

    @Test
    fun conj_returns_array_of_conjugated_complex_doubles() {
        val complex = mk.d2arrayIndices(3, 3) { i, j -> ComplexDouble(i, j) }
        val expected = mk.d2arrayIndices(3, 3) { i, j -> ComplexDouble(i, -j) }
        val actual = complex.conj()

        assertEquals(complex.shape, actual.shape)
        assertEquals(expected, actual)
    }

    @Test
    fun conj_returns_array_of_conjugated_complex_floats() {
        val complex = mk.d2arrayIndices(3, 3) { i, j -> ComplexFloat(i, j) }
        val expected = mk.d2arrayIndices(3, 3) { i, j -> ComplexFloat(i, -j) }
        val actual = complex.conj()

        assertEquals(complex.shape, actual.shape)
        assertEquals(expected, actual)
    }

    @Test
    fun conj_for_empty_complex_float_arrays() {
        val complex = mk.ndarray(emptyList<ComplexFloat>())
        val conj = complex.conj()

        assertEquals(complex.shape, conj.shape)
        assertTrue(conj.isEmpty())
    }

    @Test
    fun conj_for_empty_complex_double_arrays() {
        val complex = mk.ndarray(emptyList<ComplexDouble>())
        val conj = complex.conj()

        assertEquals(complex.shape, conj.shape)
        assertTrue(conj.isEmpty())
    }

    @Test
    fun testSumOfComplexFloatArray() {
        val complex = mk.d2arrayIndices(3, 4) { i, j -> ComplexFloat(i + j, i - j) }

        assertEquals(ComplexFloat(30f, -6f), complex.sum())
        assertEquals(ComplexFloat(21f, -3f), complex[1..2, 1..3].sum())
        assertEquals(ComplexFloat.zero, mk.ndarray(emptyList<ComplexFloat>()).sum())
    }

    @Test
    fun testSumOfComplexDoubleArray() {
        val complex = mk.d2arrayIndices(3, 4) { i, j -> ComplexDouble(i + j, i - j) }

        assertEquals(ComplexDouble(30.0, -6.0), complex.sum())
        assertEquals(ComplexDouble(21.0, -3.0), complex[1..2, 1..3].sum())
        assertEquals(ComplexDouble.zero, mk.ndarray(emptyList<ComplexDouble>()).sum())
    }

    @Test
    fun testSumOfComplexArrayIsCompensated() {
        val floats = mk.ndarray(mk[ComplexFloat(16777216f, -16777216f), ComplexFloat(1f, -1f), ComplexFloat(1f, -1f)])
        assertEquals(ComplexFloat(16777218f, -16777218f), floats.sum())

        val doubles = mk.ndarray(
            mk[ComplexDouble(9007199254740992.0, -9007199254740992.0), ComplexDouble(1.0, -1.0), ComplexDouble(1.0, -1.0)]
        )
        assertEquals(ComplexDouble(9007199254740994.0, -9007199254740994.0), doubles.sum())
    }

    @Test
    fun testSumOfComplexArrayWithInfinityOrOverflow() {
        val floats = mk.ndarray(
            mk[ComplexFloat(Float.POSITIVE_INFINITY, Float.MAX_VALUE), ComplexFloat(1f, Float.MAX_VALUE), ComplexFloat(1f, 0f)]
        )
        assertEquals(ComplexFloat(Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY), floats.sum())

        val doubles = mk.ndarray(
            mk[ComplexDouble(Double.POSITIVE_INFINITY, Double.MAX_VALUE), ComplexDouble(1.0, Double.MAX_VALUE), ComplexDouble(1.0, 0.0)]
        )
        assertEquals(ComplexDouble(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY), doubles.sum())
    }

    @Test
    fun testSumOfComplexArrayNearMaxValue() {
        val f = Float.MAX_VALUE
        val fUlp = 2f.pow(104)
        val floats = mk.ndarray(mk[ComplexFloat(-1.5f * fUlp, 0f), ComplexFloat(f, 0f), ComplexFloat(0f, 0f)])
        assertEquals(ComplexFloat(f - fUlp, 0f), floats.sum())
        val floatsCancelling = mk.ndarray(mk[ComplexFloat(0f, -(f - fUlp)), ComplexFloat(0f, 0.5f * fUlp), ComplexFloat(0f, f)])
        assertEquals(ComplexFloat(0f, 1.5f * fUlp), floatsCancelling.sum())
        val floatsOverflowing = mk.ndarray(mk[ComplexFloat(-1.5f * fUlp, f), ComplexFloat(f, f), ComplexFloat(1.5f * fUlp, -f)])
        assertEquals(ComplexFloat(f, f), floatsOverflowing.sum())

        val d = Double.MAX_VALUE
        val dUlp = d.ulp
        val doubles = mk.ndarray(mk[ComplexDouble(-1.5 * dUlp, 0.0), ComplexDouble(d, 0.0), ComplexDouble(0.0, 0.0)])
        assertEquals(ComplexDouble(d - dUlp, 0.0), doubles.sum())
        val doublesCancelling = mk.ndarray(mk[ComplexDouble(0.0, -(d - dUlp)), ComplexDouble(0.0, 0.5 * dUlp), ComplexDouble(0.0, d)])
        assertEquals(ComplexDouble(0.0, 1.5 * dUlp), doublesCancelling.sum())
        val doublesOverflowing = mk.ndarray(mk[ComplexDouble(-1.5 * dUlp, d), ComplexDouble(d, d), ComplexDouble(1.5 * dUlp, -d)])
        assertEquals(ComplexDouble(d, d), doublesOverflowing.sum())
    }

    @Test
    fun testAbsOfComplexDoubleNearOverflowAndUnderflow() {
        val large = ComplexDouble(3e200, 4e200)
        val small = ComplexDouble(3e-200, -4e-200)

        assertEquals(5e200, large.abs(), 1e186)
        assertEquals(5e-200, small.abs(), 1e-214)

        val actual = abs(mk.ndarray(mk[large, small]))
        assertEquals(5e200, actual[0], 1e186)
        assertEquals(5e-200, actual[1], 1e-214)
    }

    @Test
    fun testAbsOfComplexDoubleSpecialValues() {
        val inf = Double.POSITIVE_INFINITY

        assertEquals(0.0, ComplexDouble.zero.abs())
        assertEquals(0.0, ComplexDouble(-0.0, -0.0).abs())
        assertEquals(inf, ComplexDouble(-inf, 1.0).abs())
        assertEquals(inf, ComplexDouble(1.0, inf).abs())
        assertEquals(inf, ComplexDouble(inf, Double.NaN).abs())
        assertEquals(inf, ComplexDouble(Double.NaN, -inf).abs())
        assertTrue(ComplexDouble(Double.NaN, 1.0).abs().isNaN())
        assertTrue(ComplexDouble(1.0, Double.NaN).abs().isNaN())
        assertTrue(ComplexDouble.NaN.abs().isNaN())
    }
}
