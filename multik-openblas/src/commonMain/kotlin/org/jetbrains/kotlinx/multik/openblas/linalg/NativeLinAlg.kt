package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.linalg.LinAlg
import org.jetbrains.kotlinx.multik.api.linalg.LinAlgEx
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.initMemoryView

internal object NativeLinAlg : LinAlg {

    override val linAlgEx: LinAlgEx
        get() = NativeLinAlgEx

    override fun <T : Number> pow(mat: MultiArray<T, D2>, n: Int): NDArray<T, D2> {
        requireSquare(mat.shape)
        require(n >= 0) { "Matrix power must be non-negative: n = $n" }
        val dtype = mat.dtype
        if (dtype != DataType.FloatDataType && dtype != DataType.DoubleDataType) {
            throw UnsupportedOperationException("`pow` of a matrix is not supported for ${dtype.name}.")
        }

        val size = mat.shape[0]
        if (n == 0) return mk.identity(size, dtype)
        if (n == 1 || size == 0) return mat.deepCopy() as NDArray<T, D2>

        val (a, transA, lda) = mat.toBlasMatrix()
        val result = initMemoryView<T>(size * size, dtype)
        if (dtype == DataType.FloatDataType) {
            JniLinAlg.pow(
                transA, a.offset, a.data.getFloatArray(), size, lda, n, result.getFloatArray(), FloatArray(size * size)
            )
        } else {
            JniLinAlg.pow(
                transA, a.offset, a.data.getDoubleArray(), size, lda, n, result.getDoubleArray(), DoubleArray(size * size)
            )
        }
        return D2Array(result, 0, intArrayOf(size, size), dim = D2)
    }
}
