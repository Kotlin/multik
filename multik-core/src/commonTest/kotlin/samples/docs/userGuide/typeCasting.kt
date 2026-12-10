package samples.docs.userGuide

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import org.jetbrains.kotlinx.multik.ndarray.operations.toType
import kotlin.test.Test

class TypeCasting {
    @Test
    fun toType_example() {
        // SampleStart
        val a = mk.ndarray(mk[1, 2, 3])
        val b = a.toType<Double>()
        // dtype is Double, values are [1.0, 2.0, 3.0]
        // SampleEnd
    }

    @Test
    fun dataType_example() {
        // SampleStart
        val a = mk.ndarray(mk[1, 2, 3])
        val c = a.toType<Float>(DataType.FloatDataType)
        // SampleEnd
    }

    @Test
    fun multiArray_toType_example() {
        // SampleStart
        val m = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
        val row = m[0] // MultiArray<Int, D1>
        val d = row.toType<_, Double, _>()
        // SampleEnd
    }

    @Test
    fun view_copy_example() {
        val m = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
        // SampleStart
        val view = m[0] // view of the first row

        val fullCopy = view.toType<_, Double, _>(CopyStrategy.FULL)
        val meaningfulCopy = view.toType<_, Double, _>(CopyStrategy.MEANINGFUL)
        // SampleEnd
    }

    @Test
    fun casting_to_complex_example() {
        // SampleStart
        val real = mk.ndarray(mk[1.0, 2.0])
        val complex = real.toType<ComplexDouble>()
        // SampleEnd
    }
}
