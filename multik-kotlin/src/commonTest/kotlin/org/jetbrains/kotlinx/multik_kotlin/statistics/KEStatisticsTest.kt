package org.jetbrains.kotlinx.multik_kotlin.statistics

import org.jetbrains.kotlinx.multik.api.arange
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.kotlin.stat.KEStatistics
import org.jetbrains.kotlinx.multik.ndarray.data.DN
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.initMemoryView
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class KEStatisticsTest {

    @Test
    fun test_median() {
        val a = mk.ndarray(mk[mk[10, 7, 4], mk[3, 2, 1]])
        assertEquals(3.5, mk.stat.median(a))
    }

    @Test
    fun test_simple_average() {
        val a = mk.arange<Long>(1, 11, 1)
        assertEquals(mk.stat.mean(a), mk.stat.average(a))
    }

    @Test
    fun test_average_with_weights() {
        val a = mk.arange<Long>(1, 11, 1)
        val weights = mk.arange<Long>(10, 0, -1)
        assertEquals(4.0, mk.stat.average(a, weights))
    }

    @Test
    fun test_of_mean_function_on_a_3d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[mk[0, 3], mk[1, 4]], mk[mk[2, 5], mk[6, 8]], mk[mk[7, 9], mk[10, 11]]])

        val expectedWith0Axis = mk.ndarray(mk[mk[3.0, 5.666666666666667], mk[5.666666666666667, 7.666666666666667]])
        val expectedWith1Axis = mk.ndarray(mk[mk[0.5, 3.5], mk[4.0, 6.5], mk[8.5, 10.0]])
        val expectedWith2Axis = mk.ndarray(mk[mk[1.5, 2.5], mk[3.5, 7.0], mk[8.0, 10.5]])

        assertEquals(expectedWith0Axis, mk.stat.mean(ndarray, axis = 0))
        assertEquals(expectedWith1Axis, mk.stat.mean(ndarray, axis = 1))
        assertEquals(expectedWith2Axis, mk.stat.mean(ndarray, axis = 2))
    }

    @Test
    fun test_of_mean_function_on_a_flat_ndarray() {
        val ndarray = mk.ndarray(mk[1, 2, 3, 4])
        assertEquals(2.5, KEStatistics.mean(ndarray))
    }

    @Test
    fun test_of_mean_function_on_a_2d_ndarray() {
        val ndarray = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
        assertEquals(2.5, KEStatistics.mean(ndarray))
    }

    @Test
    fun testMeanAndAverageOfByteAndShortDoNotWrap() {
        val bytes = mk.ndarray(byteArrayOf(100, 1, 100, 2, 100, 3), 3, 2)
        assertEquals(51.0, mk.stat.mean(bytes))
        assertEquals(100.0, mk.stat.mean(bytes[0..2, 0]))
        assertEquals(51.0, mk.stat.average(bytes))

        val shorts = mk.ndarray(shortArrayOf(30000, 1, 30000, 2, 30000, 3), 3, 2)
        assertEquals(15001.0, mk.stat.mean(shorts))
        assertEquals(30000.0, mk.stat.mean(shorts[0..2, 0]))
        assertEquals(15001.0, mk.stat.average(shorts))
    }

    @Test
    fun testAverageOfByteAndShortWithWeightsDoesNotWrap() {
        val bytes = mk.ndarray(byteArrayOf(3, 1))
        assertEquals(1.5, mk.stat.average(bytes, mk.ndarray(byteArrayOf(40, 120))))

        val shorts = mk.ndarray(shortArrayOf(3, 1))
        assertEquals(1.5, mk.stat.average(shorts, mk.ndarray(shortArrayOf(10000, 30000))))
    }

    @Test
    fun test_meanDN_returns_DN_dimension() {
        // Create a 5D array (DN dimension) with shape [2, 2, 2, 2, 2]
        val shape = intArrayOf(2, 2, 2, 2, 2)
        val memoryView = initMemoryView<Int>(32, DataType.IntDataType) { it }
        val ndarray = NDArray(memoryView, shape = shape, dim = DN(5))

        // meanDN along axis 0 should return NDArray<Double, DN>, not NDArray<Double, D4>
        val result: NDArray<Double, DN> = KEStatistics.meanDN(ndarray, axis = 0)

        // Verify the result shape: removing axis 0 from [2,2,2,2,2] gives [2,2,2,2]
        assertEquals(4, result.shape.size)
        assertEquals(intArrayOf(2, 2, 2, 2).toList(), result.shape.toList())
    }

    @Test
    fun testMeanAlongAnAxisWhenAnotherAxisIsEmpty() {
        assertContentEquals(intArrayOf(0), mk.stat.meanD2(mk.zeros<Int>(2, 0), axis = 0).shape)
    }
}
