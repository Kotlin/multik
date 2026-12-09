package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotSame
import kotlin.test.assertTrue

class DeepCopyTest {

    @Test
    fun testDeepCopyOfViews() {
        assertCopiesOfViews(DataType.ByteDataType) { it.toByte() }
        assertCopiesOfViews(DataType.ShortDataType) { it.toShort() }
        assertCopiesOfViews(DataType.IntDataType) { it }
        assertCopiesOfViews(DataType.LongDataType) { it.toLong() }
        assertCopiesOfViews(DataType.FloatDataType) { it.toFloat() }
        assertCopiesOfViews(DataType.DoubleDataType) { it.toDouble() }
        assertCopiesOfViews(DataType.ComplexFloatDataType) { ComplexFloat(it.toFloat(), it + 0.5f) }
        assertCopiesOfViews(DataType.ComplexDoubleDataType) { ComplexDouble(it.toDouble(), it + 0.5) }
    }

    private fun <T> assertCopiesOfViews(dtype: DataType, element: (Int) -> T) {
        for ((name, view) in views(dtype, element)) {
            val message = "${dtype.name} $name"
            val copy = view.deepCopy()
            assertEquals(view, copy, message)
            assertTrue(copy.consistent, "$message: the copy is not packed")
            assertNotSame(view.data.data, copy.data.data, "$message: the copy shares memory with the view")
            assertEquals(copy.flatten(), view.flatten(), "$message flattened")
        }
    }

    private fun <T> views(dtype: DataType, element: (Int) -> T): Map<String, MultiArray<T, *>> {
        val vector: D1Array<T> = array(dtype, element, D1, 10)
        val matrix: D2Array<T> = array(dtype, element, D2, 6, 8)
        val cube: D3Array<T> = array(dtype, element, D3, 3, 4, 5)
        val hyper: D4Array<T> = array(dtype, element, D4, 2, 3, 4, 5)
        return mapOf(
            "1D slice" to vector[2..6],
            "1D stepped slice" to vector[1..9..3],
            "transposed" to matrix.transpose(),
            "block" to matrix[1..4, 2..6],
            "one column" to matrix[0..5, 3..3],
            "transposed column" to matrix[0..5, 3..3].transpose(),
            "empty" to matrix[2 until 2],
            "3D slice" to cube[1],
            "3D block" to cube[0..1, 1..3, 1..4],
            "4D block" to hyper[0..1, 1..2, 0..3..3, 1..4],
        )
    }

    private fun <T, D : Dimension> array(dtype: DataType, element: (Int) -> T, dim: D, vararg shape: Int): NDArray<T, D> =
        NDArray(initMemoryView(shape.fold(1, Int::times), dtype, element), shape = shape, dim = dim)
}
