package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.api.arange
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.operations.asSequence
import org.jetbrains.kotlinx.multik.ndarray.operations.plus
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse

class ConcatenateTest {
    @Test
    fun `concatenate_should_concatenate_for_simple_array`() {

        val arr1 = mk.zeros<Double>(1) + 1.0
        val arr2 = mk.zeros<Double>(2) + 2.0
        val arr3 = mk.zeros<Double>(3) + 3.0
        val arr4 = mk.zeros<Double>(4) + 4.0

        val result = arr1.cat(listOf(arr2, arr3, arr4), 0)

        assertContentEquals(
            doubleArrayOf(
                1.0,
                2.0, 2.0,
                3.0, 3.0, 3.0,
                4.0, 4.0, 4.0, 4.0
            ), result.data.getDoubleArray()
        )

    }

    @Test
    fun `concatenate_should_concatenate_for_non_consistent_array`() {

        val arr1 = mk.zeros<Double>(1) + 1.0
        val arr2 = mk.zeros<Double>(2) + 2.0
        val arr3 = mk.zeros<Double>(3) + 3.0
        val arr4 = mk.zeros<Double>(10) + 4.0
        val arr5 = arr4[Slice(2, 5, 1)]

        assertFalse(arr5.consistent)
        val result = arr1.cat(listOf(arr2, arr3, arr5), 0)

        assertContentEquals(
            doubleArrayOf(
                1.0,
                2.0, 2.0,
                3.0, 3.0, 3.0,
                4.0, 4.0, 4.0, 4.0
            ), result.data.getDoubleArray()
        )

    }

    @Test
    fun `concatenate_should_concatenate_for_complex`() {

        val arr1 = mk.zeros<ComplexDouble>(1) + ComplexDouble(1.0, 0.0)
        val arr2 = mk.zeros<ComplexDouble>(2) + ComplexDouble(2.0, 0.0)
        val arr3 = mk.zeros<ComplexDouble>(3) + ComplexDouble(3.0, 0.0)
        val arr4 = mk.zeros<ComplexDouble>(4) + ComplexDouble(4.0, 0.0)


        val result = arr1.cat(listOf(arr2, arr3, arr4), 0)

        val realResult = result.asSequence().map { it.re }.toList().toDoubleArray()

        assertContentEquals(
            doubleArrayOf(
                1.0,
                2.0, 2.0,
                3.0, 3.0, 3.0,
                4.0, 4.0, 4.0, 4.0
            ),
            realResult
        )

    }

    @Test
    fun testCatEmptyListReturnsCopy() {
        val a = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
        val result = a.cat(emptyList())
        assertEquals(a, result)
        assertEquals(a, a.cat(emptyList(), axis = 1))

        result[0, 0] = 10
        assertEquals(1, a[0, 0])

        val view = mk.arange<Int>(10)[Slice(2, 8, 2)]
        assertEquals(mk.ndarray(mk[2, 4, 6, 8]), view.cat(emptyList()))

        val dn = a.asDNArray()
        assertEquals(dn, dn.cat(emptyList(), axis = 1))
        val nd = mk.arange<Int>(8).reshape(2, 2, 1, 1, 2)
        assertEquals(nd, nd.cat(emptyList(), axis = 1))

        assertFailsWith<IllegalArgumentException> { a.cat(emptyList(), axis = 2) }
    }

    @Test
    fun testCatNegativeAxis() {
        val a = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
        val b = mk.ndarray(mk[mk[5], mk[6]])
        assertEquals(mk.ndarray(mk[mk[1, 2, 5], mk[3, 4, 6]]), a.cat(b, axis = -1))
    }

    @Test
    fun testCatChecksTheShapeOfEveryArray() {
        val a = mk.ndarray(mk[mk[1, 2]])
        val b = mk.ndarray(mk[mk[3, 4]])
        val c = mk.ndarray(mk[mk[5, 6, 7]])
        assertFailsWith<IllegalArgumentException> { a.cat(listOf(b, c)) }
    }
}
