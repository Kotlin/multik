package org.jetbrains.kotlinx.multik.creation

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.operations.toDoubleArray
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals

class CreateFromCollectionTest {

    @Test
    fun testDtypeComesFromElementType() {
        val a = mk.ndarray<Double, D1>(listOf(1.0, 2.5), intArrayOf(2))
        assertContentEquals(doubleArrayOf(1.0, 2.5), a.toDoubleArray())
        assertEquals(DataType.FloatDataType, mk.ndarray(listOf(34.2f, 1f), 2, 1).dtype)
    }

    @Test
    fun testEmptyCollectionGivesEmptyArrayOfElementType() {
        assertEquals(DataType.IntDataType, mk.ndarray(emptySet<Int>(), 0, 3).dtype)
    }

    @Test
    fun testGenericCodePassesDtype() {
        fun <T : Number> vectorOf(elements: List<T>, dtype: DataType) =
            mk.ndarray(elements, intArrayOf(elements.size), D1, dtype)

        assertEquals(DataType.FloatDataType, vectorOf(listOf(1f, 2f), DataType.FloatDataType).dtype)
    }
}
