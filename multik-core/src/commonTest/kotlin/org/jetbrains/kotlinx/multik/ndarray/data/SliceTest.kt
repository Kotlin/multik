package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.d3array
import org.jetbrains.kotlinx.multik.api.d4array
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.ndarrayOf
import org.jetbrains.kotlinx.multik.api.zeros
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

class SliceTest {

    @Test
    fun testSlice1D() {
        val a = mk.ndarrayOf(1, 2, 3, 4)


        assertEquals(mk.ndarrayOf(2, 3), a[1 until 3])
        assertTrue(a[3 until 1].isEmpty())
        assertEquals(mk.ndarrayOf(1, 3), a[sl.bounds..2])
    }

    @Test
    fun testSlice2D() {
        val a = mk.d2array(3, 3) { it }

        assertEquals(mk.ndarray(mk[mk[3, 4, 5], mk[6, 7, 8]]), a[1 until 3])
        assertEquals(mk.ndarray(mk[mk[2], mk[5]]), a[0 until 2, 2 until 3])
        assertEquals(mk.ndarrayOf(3), a[1, 0 until 1])
        assertEquals(mk.ndarrayOf(5), a[1 until 2, 2])
    }

    @Test
    fun testSlice3D() {
        val a = mk.d3array(3, 3, 3) { it }

        assertEquals(mk.d3array(2, 3, 3) { it + 9 }, a[1 until 3])
        assertEquals(
            mk.ndarray(mk[mk[mk[3, 4, 5], mk[6, 7, 8]], mk[mk[12, 13, 14], mk[15, 16, 17]]]),
            a[0 until 2, 1 until 3, sl.bounds]
        )
        assertEquals(mk.ndarrayOf(15, 16), a[1, 2, 0 until 2])
        assertEquals(mk.ndarrayOf(11, 14), a[1, 0 until 2, 2])
        assertEquals(mk.ndarrayOf(5, 14), a[0 until 2, 1, 2])
        assertEquals(mk.ndarray(mk[mk[4, 7], mk[13, 16]]), a[0 until 2, 1 until 3, 1])
        assertEquals(mk.ndarray(mk[mk[4, 5], mk[13, 14]]), a[0 until 2, 1, 1 until 3])
        assertEquals(mk.ndarray(mk[mk[10, 11], mk[13, 14]]), a[1, 0 until 2, 1 until 3])
    }

    @Test
    fun testSlice4D() {
        val a = mk.d4array(2, 2, 2, 2) { it }
        assertEquals(a, a[sl.bounds])
        assertEquals(mk.ndarray(mk[mk[mk[mk[5]]]]), a[0 until 1, 1 until 2, 0 until 1, 1 until 2])
        assertEquals(mk.ndarray(mk[mk[mk[5]]]), a[0 until 1, 1, 0 until 1, (1 until 2)..1])
        assertEquals(mk.ndarray(mk[mk[7]]), a[0 until 1, 1, 1, 1 until 2])
        assertEquals(mk.ndarrayOf(6), a[0 until 1, 1, 1, 0])
    }

    @Test
    fun testMinusOneEndsARangeAtTheEndOfTheAxis() {
        val a = mk.ndarrayOf(1, 2, 3)
        val m = mk.d2array(3, 3) { it }

        assertEquals(mk.ndarrayOf(2, 3), a[1..-1])
        assertEquals(mk.ndarray(mk[mk[1, 2], mk[4, 5]]), m[0..1, 1..-1])
    }

    @Test
    fun testRangeThatSelectsNoIndexIsEmpty() {
        val a = mk.ndarrayOf(1, 2, 3)
        val m = mk.d2array(3, 3) { it }

        assertTrue(a[0.r until 0].isEmpty())
        assertTrue(a[5 until 5].isEmpty())
        assertTrue(a[3..sl.last].isEmpty())
        assertContentEquals(intArrayOf(0, 2), m[0.r until 0, 0..1].shape)
    }

    @Test
    fun testEmptyRangeKeepsTheOtherAxes() {
        val m = mk.d2array(2, 3) { it }

        assertContentEquals(intArrayOf(0, 3), m[1 until 1].shape)
        assertContentEquals(intArrayOf(2, 0), m.slice<Int, D2, D2>(1 until 1, axis = 1).shape)
    }

    @Test
    fun testSlicingAnEmptyAxis() {
        val a = mk.zeros<Int>(0)
        val m = mk.zeros<Int>(0, 3)

        assertTrue(a[0 until 0].isEmpty())
        assertTrue(a[sl.bounds].isEmpty())
        assertContentEquals(intArrayOf(0, 3), m[sl.bounds].shape)
        assertContentEquals(intArrayOf(0, 2), m[0 until 0, 0..1].shape)
    }

    @Test
    fun testRangePastTheEndOfTheAxisThrows() {
        val a = mk.ndarrayOf(1, 2, 3, 4, 5)
        val view = a[0..2]
        val m = mk.d2array(3, 3) { it }

        assertFailsWith<IllegalStateException> { view[0..3] }
        assertFailsWith<IllegalStateException> { view[sl.first..3] }
        assertFailsWith<IllegalStateException> { a[(1..5)..2] }
        assertFailsWith<IllegalStateException> { m[0..1, 0..3] }
        assertEquals(mk.ndarrayOf(1, 3, 5), a[(0..5)..2])
    }

    @Test
    fun testBase() {
        // `base` always points at the array that owns the buffer, not at the immediate parent view.
        val a = mk.ndarrayOf(0, 1, 2, 3, 4, 5)
        val b = a[1 until 5]
        val c = a[1 until 3]
        assertSame(null, a.base)
        assertSame(a, b.base)
        assertSame(a, c.base)

        val a2 = a.reshape(3, 2)
        val b2 = b.reshape(4, 1)
        assertSame(a, a2.base)
        // (4, 1) is expressible with strides over the slice, so no copy is made.
        assertSame(a, b2.base)

        val d1 = b2.squeeze()
        val d2 = d1.unsqueeze()
        assertSame(a, d1.base)
        assertSame(a, d2.base)

        val e = b2.transpose()
        assertSame(a, e.base)

        val f = a2[1]
        assertSame(a, f.base)

        val x = b2.deepCopy()
        val y = b2.copy()
        assertSame(null, x.base)
        assertSame(null, y.base)

        val z = a2.asDNArray()
        assertSame(a, z.base)
    }
}
