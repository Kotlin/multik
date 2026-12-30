package org.jetbrains.kotlinx.multik.openblas.math

import org.jetbrains.kotlinx.multik.api.d1array
import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.openblas.*
import kotlin.experimental.ExperimentalNativeApi
import kotlin.math.*
import kotlin.test.Test
import kotlin.test.assertEquals

class NativeMathTest : NativeTestBase() {

    private lateinit var floatNdarray: D2Array<Float>

    override fun extraSetUp() {
        floatNdarray = data.getFloatM(2)
    }

    // --- argMax / argMin ---

    @Test
    fun `argMax of Float 2D array`() {
        assertEquals(3, NativeMath.argMax(floatNdarray))
    }

    @Test
    fun `argMin of Float 2D array`() {
        assertEquals(0, NativeMath.argMin(floatNdarray))
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun `argMax of Double 2D array`() {
        val ndarray = data.getDoubleM(3)
        val maxIdx = NativeMath.argMax(ndarray)
        // Verify the element at maxIdx is indeed the largest
        val maxVal = ndarray.data[maxIdx]
        for (i in 0 until ndarray.size) {
            assert(ndarray.data[i] <= maxVal) { "Element at $i (${ndarray.data[i]}) > element at $maxIdx ($maxVal)" }
        }
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun `argMin of Double 2D array`() {
        val ndarray = data.getDoubleM(3)
        val minIdx = NativeMath.argMin(ndarray)
        val minVal = ndarray.data[minIdx]
        for (i in 0 until ndarray.size) {
            assert(ndarray.data[i] >= minVal) { "Element at $i (${ndarray.data[i]}) < element at $minIdx ($minVal)" }
        }
    }

    // --- max / min / sum ---

    @Test
    fun `max of Float 2D array`() {
        assertEquals(0.97374254f, NativeMath.max(floatNdarray))
    }

    @Test
    fun `min of Float 2D array`() {
        assertEquals(0.22631526f, NativeMath.min(floatNdarray))
    }

    @Test
    fun `sum of Float 2D array`() {
        assertFloatingNumber(2.5102746f, NativeMath.sum(floatNdarray))
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun `max of Double 2D array`() {
        val ndarray = data.getDoubleM(3)
        val maxVal = NativeMath.max(ndarray)
        for (i in 0 until ndarray.size) {
            assert(ndarray.data[i] <= maxVal) { "Element at $i (${ndarray.data[i]}) > max ($maxVal)" }
        }
    }

    @Test
    @OptIn(ExperimentalNativeApi::class)
    fun `min of Double 2D array`() {
        val ndarray = data.getDoubleM(3)
        val minVal = NativeMath.min(ndarray)
        for (i in 0 until ndarray.size) {
            assert(ndarray.data[i] >= minVal) { "Element at $i (${ndarray.data[i]}) < min ($minVal)" }
        }
    }

    @Test
    fun `sum of Double 2D array`() {
        val ndarray = data.getDoubleM(2)
        val expected = (0 until ndarray.size).sumOf { ndarray.data[it] }
        assertFloatingNumber(expected, NativeMath.sum(ndarray))
    }

    // --- cumSum ---

    @Test
    fun `cumSum of Int 1D array`() {
        val a = mk.ndarray(mk[1, 2, 3, 4, 5])
        val result = NativeMath.cumSum(a)
        assertEquals(mk.ndarray(mk[1, 3, 6, 10, 15]), result)
    }

    @Test
    fun `cumSum of Double 2D array`() {
        val a = mk.ndarray(mk[mk[1.0, 2.0], mk[3.0, 4.0]])
        val result = NativeMath.cumSum(a)
        assertFloatingNDArray(mk.ndarray(mk[1.0, 3.0, 6.0, 10.0]), result)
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

        assertEquals(mk.ndarray(expected), NativeMath.cumSum(mk.ndarray(values)))
        assertEquals(mk.ndarray(expected), NativeMath.cumSum(view))
    }

    // --- exp ---

    @Test
    fun `exp promotes to Double`() {
        // Expected: exp applied element-wise to floatNdarray, promoted to Double
        val expected = mk.ndarray(
            mk[mk[1.2539709297612778, 1.499692498450485],
                mk[2.47182503414346, 2.647835581718662]]
        )
        assertFloatingNDArray(expected, NativeMathEx.exp(floatNdarray))
    }

    @Test
    fun `expF preserves Float`() {
        val result = NativeMathEx.expF(floatNdarray)
        // Verify against manual exp of known values
        for (i in 0 until floatNdarray.size) {
            assertFloatingNumber(exp(floatNdarray.data[i]), result.data[i], epsilon = 1e-5f)
        }
    }

    @Test
    fun `expCF with ComplexFloat`() {
        // exp(a+bi) = e^a * (cos(b) + i*sin(b))
        val a = mk.d2array(2, 2) { ComplexFloat(0.5f * it, 0.3f * it) }
        val result = NativeMathEx.expCF(a)
        for (i in 0 until a.size) {
            val re = a.data[i].re
            val im = a.data[i].im
            val expectedRe = exp(re) * cos(im)
            val expectedIm = exp(re) * sin(im)
            assertFloatingNumber(expectedRe, result.data[i].re, epsilon = 1e-5f)
            assertFloatingNumber(expectedIm, result.data[i].im, epsilon = 1e-5f)
        }
    }

    @Test
    fun `expCD with ComplexDouble`() {
        val a = mk.d2array(2, 2) { ComplexDouble(0.5 * it, 0.3 * it) }
        val result = NativeMathEx.expCD(a)
        for (i in 0 until a.size) {
            val re = a.data[i].re
            val im = a.data[i].im
            val expectedRe = exp(re) * cos(im)
            val expectedIm = exp(re) * sin(im)
            assertFloatingNumber(expectedRe, result.data[i].re, epsilon = 1e-8)
            assertFloatingNumber(expectedIm, result.data[i].im, epsilon = 1e-8)
        }
    }

    // --- log ---

    @Test
    fun `log promotes to Double`() {
        val expected = mk.ndarray(
            mk[mk[-1.4858262962985072, -0.9032262301885379],
                mk[-0.0998681176145879, -0.026608338154056003]]
        )
        assertFloatingNDArray(expected, NativeMathEx.log(floatNdarray))
    }

    @Test
    fun `logF preserves Float`() {
        val result = NativeMathEx.logF(floatNdarray)
        for (i in 0 until floatNdarray.size) {
            assertFloatingNumber(ln(floatNdarray.data[i]), result.data[i], epsilon = 1e-5f)
        }
    }

    @Test
    fun testLogOfComplexFloat() {
        val a = mk.ndarray(mk[ComplexFloat(3f, 4f), ComplexFloat(1f, -1f), ComplexFloat(1e20f, 1e20f)])
        val expected = mk.ndarray(
            mk[ComplexFloat(1.6094379f, 0.9272952f), ComplexFloat(0.3465736f, -0.7853982f),
                ComplexFloat(46.398277f, 0.7853982f)]
        )
        assertComplexFloatingNDArray(expected, NativeMathEx.logCF(a), epsilon = 1e-5f)

        val nearOne = NativeMathEx.logCF(mk.ndarray(mk[ComplexFloat(1f, 1e-3f)]))
        assertFloatingNumber(4.999998e-7f, nearOne.data[0].re, epsilon = 1e-12f)
    }

    @Test
    fun testLogOfComplexDouble() {
        val a = mk.ndarray(mk[ComplexDouble(3.0, 4.0), ComplexDouble(1.0, -1.0), ComplexDouble(1e200, 1e200)])
        val expected = mk.ndarray(
            mk[ComplexDouble(1.6094379124341003, 0.9272952180016122),
                ComplexDouble(0.34657359027997264, -0.7853981633974483),
                ComplexDouble(460.8635921890891, 0.7853981633974483)]
        )
        assertComplexFloatingNDArray(expected, NativeMathEx.logCD(a), epsilon = 1e-12)
    }

    // --- sin ---

    @Test
    fun `sin promotes to Double`() {
        val expected =
            mk.ndarray(mk[mk[0.22438827641771292, 0.39425779276225403], mk[0.7863984442713585, 0.826995590204087]])
        assertFloatingNDArray(expected, NativeMathEx.sin(floatNdarray))
    }

    @Test
    fun `sinF preserves Float`() {
        val result = NativeMathEx.sinF(floatNdarray)
        for (i in 0 until floatNdarray.size) {
            assertFloatingNumber(sin(floatNdarray.data[i]), result.data[i], epsilon = 1e-5f)
        }
    }

    @Test
    fun `sinCD with ComplexDouble`() {
        // sin(a+bi) = sin(a)*cosh(b) + i*cos(a)*sinh(b)
        val a = mk.d1array(3) { ComplexDouble(0.5 * it, 0.3 * it) }
        val result = NativeMathEx.sinCD(a)
        for (i in 0 until a.size) {
            val re = a.data[i].re
            val im = a.data[i].im
            val expectedRe = sin(re) * cosh(im)
            val expectedIm = cos(re) * sinh(im)
            assertFloatingNumber(expectedRe, result.data[i].re, epsilon = 1e-8)
            assertFloatingNumber(expectedIm, result.data[i].im, epsilon = 1e-8)
        }
    }

    // --- cos ---

    @Test
    fun `cos promotes to Double`() {
        val expected =
            mk.ndarray(mk[mk[0.9744998211422555, 0.9189998872939189], mk[0.6177195859349023, 0.5622084077839763]])
        assertFloatingNDArray(expected, NativeMathEx.cos(floatNdarray))
    }

    @Test
    fun `cosF preserves Float`() {
        val result = NativeMathEx.cosF(floatNdarray)
        for (i in 0 until floatNdarray.size) {
            assertFloatingNumber(cos(floatNdarray.data[i]), result.data[i], epsilon = 1e-5f)
        }
    }

    @Test
    fun testCosOfComplexFloat() {
        val a = mk.ndarray(mk[ComplexFloat(1f, 1f), ComplexFloat(3f, 4f)])
        val expected = mk.ndarray(mk[ComplexFloat(0.83373f, -0.9888977f), ComplexFloat(-27.034946f, -3.8511534f)])
        assertComplexFloatingNDArray(expected, NativeMathEx.cosCF(a), epsilon = 1e-5f)
    }

    @Test
    fun testCosOfComplexDouble() {
        val a = mk.ndarray(mk[ComplexDouble(1.0, 1.0), ComplexDouble(3.0, 4.0)])
        val expected = mk.ndarray(
            mk[ComplexDouble(0.833730025131149, -0.9888977057628651),
                ComplexDouble(-27.034945603074224, -3.8511533348117775)]
        )
        assertComplexFloatingNDArray(expected, NativeMathEx.cosCD(a), epsilon = 1e-12)
    }
}
