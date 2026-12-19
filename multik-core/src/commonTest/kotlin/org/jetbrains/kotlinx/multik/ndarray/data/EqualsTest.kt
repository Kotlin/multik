package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import kotlin.test.Test
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class EqualsTest {

    @Test
    fun testDimensionEqualsNullReturnsFalse() {
        val nullDim: Dimension? = null
        val dimensions: List<Dimension> = listOf(D1, D2, D3, D4, DN(4), DN(5))
        for (dim in dimensions) {
            assertFalse(dim.equals(null))
            assertFalse(dim == nullDim)
        }
    }

    @Test
    fun testDimensionEqualsNonNull() {
        assertTrue(D1.equals(D1))
        assertTrue(D2.equals(D2))
        assertTrue(D3.equals(D3))
        assertTrue(D4.equals(D4))
        assertTrue(DN(5) == DN(5))
        assertFalse(DN(4) == DN(5))
        assertFalse(D4.equals(DN(4)))
        assertFalse(DN(4).equals(D4))
        assertFalse(D1.equals("dimension: 1"))
    }

    @Test
    fun testNDArrayEqualsNullReturnsFalse() {
        val a = mk.ndarray(mk[1, 2, 3])
        val nullArray: NDArray<Int, D1>? = null
        assertFalse(a.equals(null))
        assertFalse(a == nullArray)
    }
}
