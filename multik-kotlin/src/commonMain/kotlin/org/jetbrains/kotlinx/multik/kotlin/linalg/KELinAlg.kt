package org.jetbrains.kotlinx.multik.kotlin.linalg

import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.linalg.LinAlg
import org.jetbrains.kotlinx.multik.api.linalg.LinAlgEx
import org.jetbrains.kotlinx.multik.api.linalg.dot
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray

internal object KELinAlg : LinAlg {

    override val linAlgEx: LinAlgEx
        get() = KELinAlgEx

    override fun <T : Number> pow(mat: MultiArray<T, D2>, n: Int): NDArray<T, D2> {
        requireSquare(mat.shape)
        require(n >= 0) { "Matrix power must be non-negative: n = $n" }
        if (n == 0) return mk.identity(mat.shape[0], mat.dtype)
        if (n == 1) return mat.deepCopy() as NDArray<T, D2>

        var result: MultiArray<T, D2> = mat
        var bit = n.takeHighestOneBit() shr 1
        while (bit != 0) {
            result = dot(result, result)
            if (n and bit != 0) result = dot(result, mat)
            bit = bit shr 1
        }
        return result as NDArray<T, D2>
    }

//    override fun <T : Number> norm(mat: MultiArray<T, D2>, p: Int): Double {
//        require(p > 0) { "Power $p must be positive" }
//
//        return when (mat.dtype) {
//            DataType.DoubleDataType -> {
//                norm(mat.data.getDoubleArray(), mat.offset, mat.strides, mat.shape[0], mat.shape[1], p, mat.consistent)
//            }
//            DataType.FloatDataType -> {
//                norm(mat.data.getFloatArray(), mat.offset, mat.strides, mat.shape[0], mat.shape[1], p, mat.consistent)
//            }
//            else -> {
//                norm(mat.data, mat.offset, mat.strides, mat.shape[0], mat.shape[1], p, mat.consistent)
//            }
//        }
//    }
}
