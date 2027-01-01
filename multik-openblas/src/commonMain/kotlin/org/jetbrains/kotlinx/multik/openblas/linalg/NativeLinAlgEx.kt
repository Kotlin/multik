package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.api.ExperimentalMultikApi
import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.linalg.LinAlgEx
import org.jetbrains.kotlinx.multik.api.linalg.Norm
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.Complex
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.Dim2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.Slice
import org.jetbrains.kotlinx.multik.ndarray.data.bounds
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.initMemoryView
import org.jetbrains.kotlinx.multik.ndarray.data.set
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import org.jetbrains.kotlinx.multik.ndarray.operations.toType
import kotlin.math.max
import kotlin.math.min

internal object NativeLinAlgEx : LinAlgEx {
    override fun <T : Number> inv(mat: MultiArray<T, D2>): NDArray<Double, D2> =
        invCommon(mat.toType(CopyStrategy.MEANINGFUL))

    override fun invF(mat: MultiArray<Float, D2>): NDArray<Float, D2> =
        invCommon(if (mat.consistent) mat.copy() else mat.deepCopy())

    override fun <T : Complex> invC(mat: MultiArray<T, D2>): NDArray<T, D2> =
        invCommon(if (mat.consistent) mat.copy() else mat.deepCopy())

    private fun <T> invCommon(mat: MultiArray<T, D2>): NDArray<T, D2> {
        requireSquare(mat.shape)

        val info: Int = when (mat.dtype) {
            DataType.FloatDataType -> JniLinAlg.inv(mat.shape[0], mat.data.getFloatArray(), mat.strides[0])
            DataType.DoubleDataType -> JniLinAlg.inv(mat.shape[0], mat.data.getDoubleArray(), mat.strides[0])
            DataType.ComplexFloatDataType -> JniLinAlg.invC(mat.shape[0], mat.data.getFloatArray(), mat.strides[0])
            DataType.ComplexDoubleDataType -> JniLinAlg.invC(mat.shape[0], mat.data.getDoubleArray(), mat.strides[0])
            else -> throw UnsupportedOperationException("`inv` is not supported for ${mat.dtype.name}.")
        }

        when {
            info < 0 -> error("LAPACK getri/getrf rejected argument ${-info} passed by Multik.")
            info > 0 -> throw ArithmeticException(
                "Matrix is singular: U($info, $info) is exactly zero, so the inverse could not be computed."
            )
        }

        return mat as NDArray<T, D2>
    }

    override fun <T : Number, D : Dim2> solve(a: MultiArray<T, D2>, b: MultiArray<T, D>): NDArray<Double, D> =
        solveCommon(a.toType(CopyStrategy.MEANINGFUL), b.toType(CopyStrategy.MEANINGFUL))

    override fun <D : Dim2> solveF(a: MultiArray<Float, D2>, b: MultiArray<Float, D>): NDArray<Float, D> =
        solveCommon(a.deepCopy(), b.deepCopy())

    override fun <T : Complex, D : Dim2> solveC(a: MultiArray<T, D2>, b: MultiArray<T, D>): NDArray<T, D> =
        solveCommon(a.deepCopy(), b.deepCopy())

    private fun <T, D : Dim2> solveCommon(a: MultiArray<T, D2>, b: MultiArray<T, D>): NDArray<T, D> {
        requireSquare(a.shape)
        require(a.shape[0] == b.shape[0]) {
            "The first dimensions of the ndarrays a and b must be match: ${a.shape[0]}(a.shape[0]) != ${b.shape[0]}(b.shape[0]"
        }

        val nhrs = if (b.dim.d == 1) 1 else b.shape.last()

        val info: Int = when (a.dtype) {
            DataType.FloatDataType -> JniLinAlg.solve(
                a.shape[0], nhrs, a.data.getFloatArray(), a.strides[0], b.data.getFloatArray(), b.strides[0]
            )
            DataType.DoubleDataType -> JniLinAlg.solve(
                a.shape[0], nhrs, a.data.getDoubleArray(), a.strides[0], b.data.getDoubleArray(), b.strides[0]
            )
            DataType.ComplexFloatDataType -> JniLinAlg.solveC(
                a.shape[0], nhrs, a.data.getFloatArray(), a.strides[0], b.data.getFloatArray(), b.strides[0]
            )
            DataType.ComplexDoubleDataType -> JniLinAlg.solveC(
                a.shape[0], nhrs, a.data.getDoubleArray(), a.strides[0], b.data.getDoubleArray(), b.strides[0]
            )
            else -> throw UnsupportedOperationException("`solve` is not supported for ${a.dtype.name}.")
        }
        if (info < 0) error("LAPACK gesv rejected argument ${-info} passed by Multik.")
        if (info > 0) {
            throw ArithmeticException(
                "Matrix a is singular: U($info, $info) is exactly zero, so the solution could not be computed."
            )
        }

        return b as NDArray<T, D>
    }

    override fun normF(mat: MultiArray<Float, D2>, norm: Norm): Float {
        val (m, n) = mat.shape
        val array = if (mat.consistent) mat else mat.deepCopy()
        return JniLinAlg.norm(norm.lapackCode, m, n, array.data.getFloatArray(), array.strides[0])
    }

    override fun norm(mat: MultiArray<Double, D2>, norm: Norm): Double {
        val (m, n) = mat.shape
        val array = if (mat.consistent) mat else mat.deepCopy()
        return JniLinAlg.norm(norm.lapackCode, m, n, array.data.getDoubleArray(), array.strides[0])
    }

    override fun <T : Number> qr(mat: MultiArray<T, D2>): Pair<D2Array<Double>, D2Array<Double>> =
        qrCommon(mat, DataType.DoubleDataType)

    override fun qrF(mat: MultiArray<Float, D2>): Pair<D2Array<Float>, D2Array<Float>> =
        qrCommon(mat, DataType.FloatDataType)

    override fun <T : Complex> qrC(mat: MultiArray<T, D2>): Pair<D2Array<T>, D2Array<T>> =
        qrCommon(mat, mat.dtype)

    private fun <T, O: Any> qrCommon(mat: MultiArray<T, D2>, retDType: DataType): Pair<D2Array<O>, D2Array<O>> {
        val (m, n) = mat.shape
        val mn = min(m, n)
        if (mn == 0) {
            return Pair(mk.zeros<O, D2>(intArrayOf(m, 0), retDType), mk.zeros<O, D2>(intArrayOf(0, n), retDType))
        }
        val q = mat.toType<T, O, D2>(retDType, CopyStrategy.MEANINGFUL)
        val r = mk.zeros<O, D2>(intArrayOf(mn, n), q.dtype)

        val info: Int = when (retDType) {
            DataType.FloatDataType -> JniLinAlg.qr(m, n, q.data.getFloatArray(), q.strides[0], r.data.getFloatArray())
            DataType.DoubleDataType -> JniLinAlg.qr(m, n, q.data.getDoubleArray(), q.strides[0], r.data.getDoubleArray())
            DataType.ComplexFloatDataType -> JniLinAlg.qrC(m, n, q.data.getFloatArray(), q.strides[0], r.data.getFloatArray())
            DataType.ComplexDoubleDataType -> JniLinAlg.qrC(m, n, q.data.getDoubleArray(), q.strides[0], r.data.getDoubleArray())
            else -> throw UnsupportedOperationException("`qr` is not supported for ${retDType.name}.")
        }

        if (info < 0) error("LAPACK geqrf/orgqr rejected argument ${-info} passed by Multik.")

        // TODO internal copyOf(end: Int)
        return Pair(q[Slice.bounds, 0 until mn].deepCopy() as D2Array<O>, r)
    }

    override fun <T : Number> plu(mat: MultiArray<T, D2>): Triple<D2Array<Double>, D2Array<Double>, D2Array<Double>> =
        pluCommon(mat, DataType.DoubleDataType, 1.0)

    override fun pluF(mat: MultiArray<Float, D2>): Triple<D2Array<Float>, D2Array<Float>, D2Array<Float>> =
        pluCommon(mat, DataType.FloatDataType, 1f)

    override fun <T : Complex> pluC(mat: MultiArray<T, D2>): Triple<D2Array<T>, D2Array<T>, D2Array<T>> =
        when (mat.dtype) {
            DataType.ComplexFloatDataType -> pluCommon(mat, mat.dtype, ComplexFloat.one as T)
            DataType.ComplexDoubleDataType -> pluCommon(mat, mat.dtype, ComplexDouble.one as T)
            else -> throw UnsupportedOperationException("`plu` is not supported for ${mat.dtype.name}.")
        }

    private fun <T, O : Any> pluCommon(mat: MultiArray<T, D2>, dtype: DataType, one: O): Triple<D2Array<O>, D2Array<O>, D2Array<O>> {
        val (m, n) = mat.shape
        val mn = min(m, n)

        val ipiv = IntArray(mn)
        val a = mat.toType<T, O, D2>(dtype, CopyStrategy.MEANINGFUL)

        val info: Int = when (dtype) {
            DataType.FloatDataType -> JniLinAlg.plu(m, n, a.data.getFloatArray(), a.strides[0], ipiv)
            DataType.DoubleDataType -> JniLinAlg.plu(m, n, a.data.getDoubleArray(), a.strides[0], ipiv)
            DataType.ComplexFloatDataType -> JniLinAlg.pluC(m, n, a.data.getFloatArray(), a.strides[0], ipiv)
            DataType.ComplexDoubleDataType -> JniLinAlg.pluC(m, n, a.data.getDoubleArray(), a.strides[0], ipiv)
            else -> throw UnsupportedOperationException("`plu` is not supported for ${dtype.name}.")
        }

        if (info < 0) error("LAPACK getrf rejected argument ${-info} passed by Multik.")

        val P = mk.identity<O>(m, dtype)
        val L = mk.zeros<O, D2>(intArrayOf(m, mn), dtype)
        val U = mk.zeros<O, D2>(intArrayOf(mn, n), dtype)

        for (i in (ipiv.size - 1) downTo 0) {
            val ip = ipiv[i] - 1
            if (ip != 0) {
                for (k in 0 until P.shape[1]) {
                    P[i, k] = P[ip, k].also { P[ip, k] = P[i, k] }
                }
            }
        }

        for (i in 0 until m) {
            for (j in 0 until n) {
                when {
                    i == j -> {
                        U[i, j] = a[i, j]
                        L[i, j] = one
                    }
                    i < j && i < mn -> U[i, j] = a[i, j]
                    i > j && j < mn -> L[i, j] = a[i, j]
                }
            }
        }


        return Triple(P, L, U)
    }

    @ExperimentalMultikApi
    override fun svdF(mat: MultiArray<Float, D2>): Triple<D2Array<Float>, D1Array<Float>, D2Array<Float>> =
        svdCommon(mat, DataType.FloatDataType)

    @ExperimentalMultikApi
    override fun <T : Number> svd(mat: MultiArray<T, D2>): Triple<D2Array<Double>, D1Array<Double>, D2Array<Double>> =
        svdCommon(mat, DataType.DoubleDataType)

    @ExperimentalMultikApi
    override fun <T : Complex> svdC(mat: MultiArray<T, D2>): Triple<D2Array<T>, D1Array<T>, D2Array<T>> =
        when (mat.dtype) {
            DataType.ComplexFloatDataType -> svdCommon(mat, mat.dtype)
            DataType.ComplexDoubleDataType -> svdCommon(mat, mat.dtype)
            else -> throw UnsupportedOperationException("`svd` is not supported for ${mat.dtype.name}.")
        }

    private fun <T, O: Any> svdCommon(mat: MultiArray<T, D2>, dtype: DataType): Triple<D2Array<O>, D1Array<O>, D2Array<O>> {
        val (m, n) = mat.shape
        if (m == 0 || n == 0) {
            return Triple(mk.identity<O>(m, dtype), mk.zeros<O, D1>(intArrayOf(0), dtype), mk.identity<O>(n, dtype))
        }
        val a = mat.toType<T, O, D2>(dtype, CopyStrategy.MEANINGFUL)
        val sDtype = when (dtype) {
            DataType.ComplexFloatDataType -> DataType.FloatDataType
            DataType.ComplexDoubleDataType -> DataType.DoubleDataType
            else -> dtype
        }
        val s = mk.zeros<Number, D1>(intArrayOf(min(m, n)), sDtype)
        val u = mk.zeros<O, D2>(intArrayOf(m, m), dtype)
        val ldu = u.strides[0]
        val vt = mk.zeros<O, D2>(intArrayOf(n, n), dtype)
        val ldvt = vt.strides[0]

        val info: Int = when (dtype) {
            DataType.FloatDataType ->
                JniLinAlg.svd(
                    m, n, a.data.getFloatArray(), a.strides[0], s.data.getFloatArray(),
                    u.data.getFloatArray(), ldu, vt.data.getFloatArray(), ldvt
                )

            DataType.DoubleDataType ->
                JniLinAlg.svd(
                    m, n, a.data.getDoubleArray(), a.strides[0], s.data.getDoubleArray(),
                    u.data.getDoubleArray(), ldu, vt.data.getDoubleArray(), ldvt
                )

            DataType.ComplexFloatDataType ->
                JniLinAlg.svdC(
                    m, n, a.data.getFloatArray(), a.strides[0], s.data.getFloatArray(),
                    u.data.getFloatArray(), ldu, vt.data.getFloatArray(), ldvt
                )

            DataType.ComplexDoubleDataType ->
                JniLinAlg.svdC(
                    m, n, a.data.getDoubleArray(), a.strides[0], s.data.getDoubleArray(),
                    u.data.getDoubleArray(), ldu, vt.data.getDoubleArray(), ldvt
                )

            else -> throw UnsupportedOperationException("`svd` is not supported for ${dtype.name}.")
        }

        when {
            info == -5 -> throw IllegalArgumentException("Matrix contains NaN.")
            info < 0 -> error("LAPACK gesdd rejected argument ${-info} passed by Multik.")
            info > 0 -> throw ArithmeticException("Singular value decomposition did not converge.")
        }

        val sigma = if (dtype.isComplex()) s.toType<Number, O, D1>(dtype) else s as D1Array<O>
        return Triple(u, sigma, vt)
    }

    override fun <T : Number> eig(mat: MultiArray<T, D2>): Pair<D1Array<ComplexDouble>, D2Array<ComplexDouble>> =
        eigCommon<ComplexDouble>(mat.toType<T, Double, D2>(CopyStrategy.MEANINGFUL), true)
            as Pair<D1Array<ComplexDouble>, D2Array<ComplexDouble>>

    override fun eigF(mat: MultiArray<Float, D2>): Pair<D1Array<ComplexFloat>, D2Array<ComplexFloat>> =
        eigCommon<ComplexFloat>(mat.deepCopy(), true) as Pair<D1Array<ComplexFloat>, D2Array<ComplexFloat>>

    override fun <T : Complex> eigC(mat: MultiArray<T, D2>): Pair<D1Array<T>, D2Array<T>> =
        eigCommon<T>(mat.deepCopy(), true) as Pair<D1Array<T>, D2Array<T>>

    override fun <T : Number> eigVals(mat: MultiArray<T, D2>): D1Array<ComplexDouble> =
        eigCommon<ComplexDouble>(mat.toType<T, Double, D2>(CopyStrategy.MEANINGFUL), false).first

    override fun eigValsF(mat: MultiArray<Float, D2>): D1Array<ComplexFloat> =
        eigCommon<ComplexFloat>(mat.deepCopy(), false).first

    override fun <T : Complex> eigValsC(mat: MultiArray<T, D2>): D1Array<T> =
        eigCommon<T>(mat.deepCopy(), false).first

    private fun <O : Complex> eigCommon(mat: MultiArray<*, D2>, computeVectors: Boolean): Pair<D1Array<O>, D2Array<O>?> {
        requireSquare(mat.shape)

        val n = mat.shape.first()
        val computeV = if (computeVectors) 'V' else 'N'
        val dtype = when (mat.dtype) {
            DataType.FloatDataType, DataType.ComplexFloatDataType -> DataType.ComplexFloatDataType
            DataType.DoubleDataType, DataType.ComplexDoubleDataType -> DataType.ComplexDoubleDataType
            else -> throw UnsupportedOperationException("`eig` is not supported for ${mat.dtype.name}.")
        }
        val w = mk.zeros<O, D1>(intArrayOf(n), dtype)
        val vr = if (computeVectors) mk.zeros<O, D2>(intArrayOf(n, n), dtype) else null
        if (n == 0) return Pair(w, vr)

        val info = when (mat.dtype) {
            DataType.FloatDataType ->
                JniLinAlg.eig(n, mat.data.getFloatArray(), w.data.getFloatArray(), computeV, vr?.data?.getFloatArray())
            DataType.DoubleDataType ->
                JniLinAlg.eig(n, mat.data.getDoubleArray(), w.data.getDoubleArray(), computeV, vr?.data?.getDoubleArray())
            DataType.ComplexFloatDataType ->
                JniLinAlg.eigC(n, mat.data.getFloatArray(), w.data.getFloatArray(), computeV, vr?.data?.getFloatArray())
            else ->
                JniLinAlg.eigC(n, mat.data.getDoubleArray(), w.data.getDoubleArray(), computeV, vr?.data?.getDoubleArray())
        }

        when {
            info == -5 -> throw IllegalArgumentException("Matrix contains NaN.")
            info < 0 -> error("LAPACK geev rejected argument ${-info} passed by Multik.")
            info > 0 -> throw ArithmeticException(
                "Eigenvalue computation did not converge: only eigenvalues ${info + 1}..$n were computed."
            )
        }

        return Pair(w, vr)
    }

    override fun <T : Number> dotMM(a: MultiArray<T, D2>, b: MultiArray<T, D2>): NDArray<T, D2> =
        dotMMCommon(a, b)

    override fun <T : Complex> dotMMComplex(a: MultiArray<T, D2>, b: MultiArray<T, D2>): NDArray<T, D2> =
        dotMMCommon(a, b)

    private fun <T> dotMMCommon(a: MultiArray<T, D2>, b: MultiArray<T, D2>): NDArray<T, D2> {
        requireDotShape(a.shape, b.shape)

        val shape = intArrayOf(a.shape[0], b.shape[1])
        val size = shape.reduce(Int::times)
        val m = a.shape[0]
        val k = a.shape[1]
        val n = b.shape[1]

        val (aN, transA, lda) = a.toBlasMatrix()
        val (bN, transB, ldb) = b.toBlasMatrix()

        val cView = initMemoryView<T>(size, a.dtype)

        when (a.dtype) {
            DataType.FloatDataType ->
                JniLinAlg.dotMM(
                    transA, aN.offset, aN.data.getFloatArray(), m, k, lda,
                    transB, bN.offset, bN.data.getFloatArray(), n, ldb, cView.getFloatArray()
                )
            DataType.DoubleDataType ->
                JniLinAlg.dotMM(
                    transA, aN.offset, aN.data.getDoubleArray(), m, k, lda,
                    transB, bN.offset, bN.data.getDoubleArray(), n, ldb, cView.getDoubleArray()
                )
            DataType.ComplexFloatDataType ->
                JniLinAlg.dotMMC(
                    transA, aN.flatOffset, aN.data.getFloatArray(), m, k, lda,
                    transB, bN.flatOffset, bN.data.getFloatArray(), n, ldb, cView.getFloatArray()
                )
            DataType.ComplexDoubleDataType ->
                JniLinAlg.dotMMC(
                    transA, aN.flatOffset, aN.data.getDoubleArray(), m, k, lda,
                    transB, bN.flatOffset, bN.data.getDoubleArray(), n, ldb, cView.getDoubleArray()
                )
            else -> throw UnsupportedOperationException("`dot` of two matrices is not supported for ${a.dtype.name}.")
        }

        return D2Array(cView, 0, shape, dim = D2)
    }

    override fun <T : Number> dotMV(a: MultiArray<T, D2>, b: MultiArray<T, D1>): NDArray<T, D1> =
        dotMVCommon(a, b)

    override fun <T : Complex> dotMVComplex(a: MultiArray<T, D2>, b: MultiArray<T, D1>): NDArray<T, D1> =
        dotMVCommon(a, b)

    private fun <T> dotMVCommon(a: MultiArray<T, D2>, b: MultiArray<T, D1>): NDArray<T, D1> {
        requireDotShape(a.shape, b.shape)

        val size = a.shape[0]
        val shape = intArrayOf(size)
        val m = a.shape[0]
        val n = a.shape[1]

        val (aN, transA, lda) = a.toBlasMatrix()
        val rows = if (transA) n else m
        val cols = if (transA) m else n

        val cView = initMemoryView<T>(size, a.dtype)

        when (a.dtype) {
            DataType.FloatDataType ->
                JniLinAlg.dotMV(
                    transA, aN.offset, aN.data.getFloatArray(), rows, cols, lda,
                    b.offset, b.data.getFloatArray(), b.strides[0], cView.getFloatArray()
                )
            DataType.DoubleDataType ->
                JniLinAlg.dotMV(
                    transA, aN.offset, aN.data.getDoubleArray(), rows, cols, lda,
                    b.offset, b.data.getDoubleArray(), b.strides[0], cView.getDoubleArray()
                )
            DataType.ComplexFloatDataType ->
                JniLinAlg.dotMVC(
                    transA, aN.flatOffset, aN.data.getFloatArray(), rows, cols, lda,
                    b.flatOffset, b.data.getFloatArray(), b.strides[0], cView.getFloatArray()
                )
            DataType.ComplexDoubleDataType ->
                JniLinAlg.dotMVC(
                    transA, aN.flatOffset, aN.data.getDoubleArray(), rows, cols, lda,
                    b.flatOffset, b.data.getDoubleArray(), b.strides[0], cView.getDoubleArray()
                )
            else -> throw UnsupportedOperationException("`dot` of a matrix and a vector is not supported for ${a.dtype.name}.")
        }

        return D1Array(cView, 0, shape, dim = D1)
    }

    override fun <T : Number> dotVV(a: MultiArray<T, D1>, b: MultiArray<T, D1>): T {
        require(a.size == b.size) { "Vector sizes don't match: ${a.size} != ${b.size}" }

        return when (a.dtype) {
            DataType.FloatDataType ->
                JniLinAlg.dotVV(a.size, a.offset, a.data.getFloatArray(), a.strides[0], b.offset, b.data.getFloatArray(), b.strides[0])
            DataType.DoubleDataType ->
                JniLinAlg.dotVV(a.size, a.offset, a.data.getDoubleArray(), a.strides[0], b.offset, b.data.getDoubleArray(), b.strides[0])
            else -> throw UnsupportedOperationException("`dot` of two vectors is not supported for ${a.dtype.name}.")
        } as T
    }

    override fun <T : Complex> dotVVComplex(a: MultiArray<T, D1>, b: MultiArray<T, D1>): T {
        require(a.size == b.size) { "Vector sizes don't match: ${a.size} != ${b.size}" }

        return when (a.dtype) {
            DataType.ComplexFloatDataType ->
                JniLinAlg.dotVVC(a.size, a.flatOffset, a.data.getFloatArray(), a.strides[0], b.flatOffset, b.data.getFloatArray(), b.strides[0])
            DataType.ComplexDoubleDataType ->
                JniLinAlg.dotVVC(a.size, a.flatOffset, a.data.getDoubleArray(), a.strides[0], b.flatOffset, b.data.getDoubleArray(), b.strides[0])
            else -> throw UnsupportedOperationException("`dot` of two complex vectors is not supported for ${a.dtype.name}.")
        } as T
    }
}

private fun requireDotShape(aShape: IntArray, bShape: IntArray) = require(aShape[1] == bShape[0]) {
    "Shapes mismatch: shapes " +
        "${aShape.joinToString(prefix = "(", postfix = ")")} and " +
        "${bShape.joinToString(prefix = "(", postfix = ")")} not aligned: " +
        "${aShape[1]} (dim 1) != ${bShape[0]} (dim 0)"
}

/**
 * A matrix as BLAS reads it: row-major from the offset of [array], [ld] elements apart from row to row,
 * and transposed if [trans] is set.
 */
internal data class BlasMatrix<T>(val array: MultiArray<T, D2>, val trans: Boolean, val ld: Int) {
    init {
        // BLAS does not fail on a smaller ld: it prints to stderr and leaves the result unwritten.
        val rowLength = if (trans) array.shape[0] else array.shape[1]
        check(ld >= max(rowLength, 1)) { "BLAS leading dimension $ld is less than the row length $rowLength." }
    }
}

/**
 * Lays this matrix out for BLAS: in place when its strides allow it, as a packed copy otherwise.
 *
 * BLAS needs unit stride along one axis and, along the other, a stride no less than the length of the unit-stride axis.
 * The stride of an axis of length 1 is never used, so it is not checked: such an axis, as in `a[0]` of a 3D array
 * or in a single column, may have a stride smaller than BLAS accepts.
 */
internal fun <T> MultiArray<T, D2>.toBlasMatrix(): BlasMatrix<T> {
    val (rows, cols) = shape
    val (rowStride, colStride) = strides
    return when {
        (cols == 1 || colStride == 1) && (rows == 1 || rowStride >= max(cols, 1)) ->
            BlasMatrix(this, trans = false, ld = if (rows == 1) max(cols, 1) else rowStride)

        (rows == 1 || rowStride == 1) && (cols == 1 || colStride >= max(rows, 1)) ->
            BlasMatrix(this, trans = true, ld = if (cols == 1) max(rows, 1) else colStride)

        else -> BlasMatrix(deepCopy(), trans = false, ld = max(cols, 1))
    }
}

/**
 * Offset of this complex array in the flat array behind it, which holds the real and imaginary parts of each element
 * in turn. BLAS takes a pointer to that flat array but counts strides in elements.
 */
private val MultiArray<*, *>.flatOffset: Int get() = 2 * offset


internal fun requireSquare(shape: IntArray) = require(shape[0] == shape[1]) {
    "Ndarray must be square: shape = ${shape.joinToString(",", "(", ")")}"
}
