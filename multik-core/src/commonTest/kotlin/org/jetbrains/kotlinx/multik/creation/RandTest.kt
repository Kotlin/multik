package org.jetbrains.kotlinx.multik.creation

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.rand
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContains
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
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

    /** Checks that the arrays created with a seed or a generator hold the values that [draw] gives for `Random(42)`. */
    private fun <T : Number> assertDrawnFromSeed(arrays: List<D1Array<T>>, draw: Random.() -> T) {
        val random = Random(42)
        val expected = List(size) { random.draw() }
        for (a in arrays.drop(2)) {
            assertEquals(expected, a.toList())
        }
    }

    @Test
    fun testRandWithDoubleBounds() {
        val arrays = randInAllWays(1.0, 3.0)
        assertDrawnFromSeed(arrays) { nextDouble(1.0, 3.0) }
        for (a in arrays) {
            assertEquals(DataType.DoubleDataType, a.dtype)
            assertTrue(a.toList().all { it >= 1.0 && it < 3.0 }, "$a")
            assertTrue(a.toList().any { it % 1.0 != 0.0 }, "Only whole numbers in $a")
        }
    }

    @Test
    fun testRandWithFloatBounds() {
        val arrays = randInAllWays(1f, 3f)
        // On Kotlin/JS only storing a Float in an array rounds it to 32 bits.
        assertDrawnFromSeed(arrays) { floatArrayOf(nextDouble(1.0, 3.0).toFloat())[0] }
        for (a in arrays) {
            assertEquals(DataType.FloatDataType, a.dtype)
            assertTrue(a.toList().all { it in 1f..3f }, "$a")
            assertTrue(a.toList().any { it % 1f != 0f }, "Only whole numbers in $a")
        }
    }

    @Test
    fun testRandWithIntBounds() {
        val arrays = randInAllWays(-5, 5)
        assertDrawnFromSeed(arrays) { nextInt(-5, 5) }
        for (a in arrays) {
            assertEquals(DataType.IntDataType, a.dtype)
            assertTrue(a.toList().all { it in -5 until 5 }, "$a")
        }
    }

    @Test
    fun testRandWithLongBounds() {
        val from = Int.MAX_VALUE + 1L
        val arrays = randInAllWays(from, from + 10L)
        assertDrawnFromSeed(arrays) { nextLong(from, from + 10L) }
        for (a in arrays) {
            assertEquals(DataType.LongDataType, a.dtype)
            assertTrue(a.toList().all { it in from until from + 10L }, "$a")
        }
    }

    @Test
    fun testRandWithShortOrByteBoundsIsNotSupported() {
        val short = assertFailsWith<UnsupportedOperationException> { mk.rand<Short, D1>(1, 3, size) }
        assertContains(short.message!!, "ShortDataType")
        val byte = assertFailsWith<UnsupportedOperationException> { mk.rand<Byte, D1>(1, 3, size) }
        assertContains(byte.message!!, "ByteDataType")
    }
}
