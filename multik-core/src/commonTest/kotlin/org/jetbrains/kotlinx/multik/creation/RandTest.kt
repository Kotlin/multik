package org.jetbrains.kotlinx.multik.creation

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.rand
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class RandTest {
    private val size = 100

    private inline fun <reified T : Number> randInAllWays(from: T, until: T): List<D1Array<T>> = listOf(
        mk.rand<T, D1>(from, until, size),
        mk.rand<T, D1>(from, until, intArrayOf(size)),
        mk.rand<T, D1>(42, from, until, size),
        mk.rand<T, D1>(42, from, until, intArrayOf(size)),
        mk.rand<T, D1>(Random(42), from, until, size),
        mk.rand<T, D1>(Random(42), from, until, intArrayOf(size)),
    )

    @Test
    fun testRandWithDoubleBounds() {
        for (a in randInAllWays(1.0, 3.0)) {
            assertEquals(DataType.DoubleDataType, a.dtype)
            assertTrue(a.toList().all { it >= 1.0 && it < 3.0 }, "$a")
            assertTrue(a.toList().any { it % 1.0 != 0.0 }, "Only whole numbers in $a")
        }
    }

    @Test
    fun testRandWithFloatBounds() {
        for (a in randInAllWays(1f, 3f)) {
            assertEquals(DataType.FloatDataType, a.dtype)
            assertTrue(a.toList().all { it in 1f..3f }, "$a")
            assertTrue(a.toList().any { it % 1f != 0f }, "Only whole numbers in $a")
        }
    }

    @Test
    fun testRandWithIntBounds() {
        for (a in randInAllWays(-5, 5)) {
            assertEquals(DataType.IntDataType, a.dtype)
            assertTrue(a.toList().all { it in -5 until 5 && it % 1 == 0 }, "$a")
        }
    }

    @Test
    fun testRandWithLongBounds() {
        val from = Int.MAX_VALUE + 1L
        for (a in randInAllWays(from, from + 10L)) {
            assertEquals(DataType.LongDataType, a.dtype)
            assertTrue(a.toList().all { it in from until from + 10L }, "$a")
        }
    }
}
