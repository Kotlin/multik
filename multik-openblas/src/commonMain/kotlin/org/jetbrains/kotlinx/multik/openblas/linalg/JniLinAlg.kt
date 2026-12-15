package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat

internal expect object JniLinAlg {
    /**
     * Writes [a] raised to [power] into [result].
     *
     * @param transA transposed matrix [a]
     * @param offsetA offset of the matrix [a]
     * @param n number of rows and columns of the matrix [a]
     * @param lda first dimension of the matrix [a]
     * @param power exponent, at least 2
     * @param work scratch array of n * n elements
     */
    fun pow(transA: Boolean, offsetA: Int, a: FloatArray, n: Int, lda: Int, power: Int, result: FloatArray, work: FloatArray)
    fun pow(transA: Boolean, offsetA: Int, a: DoubleArray, n: Int, lda: Int, power: Int, result: DoubleArray, work: DoubleArray)
    fun norm(norm: Char, m: Int, n: Int, mat: FloatArray, lda: Int): Float
    fun norm(norm: Char, m: Int, n: Int, mat: DoubleArray, lda: Int): Double

    /**
     * @param n number of rows and columns of the matrix [mat]
     * @param mat square matrix
     * @param lda first dimension of the matrix [mat]
     * @return int:
     * = 0 - successful exit
     * < 0 - if number = -i, the i-th argument had an illegal value
     * > 0 if number = i, U(i,i) is exactly zero; the matrix is singular and its inverse could not be computed.
     */
    fun inv(n: Int, mat: FloatArray, lda: Int): Int
    fun inv(n: Int, mat: DoubleArray, lda: Int): Int
    fun invC(n: Int, mat: FloatArray, lda: Int): Int
    fun invC(n: Int, mat: DoubleArray, lda: Int): Int

    fun qr(m: Int, n: Int, qa: FloatArray, lda: Int, r: FloatArray): Int
    fun qr(m: Int, n: Int, qa: DoubleArray, lda: Int, r: DoubleArray): Int
    fun qrC(m: Int, n: Int, qa: FloatArray, lda: Int, r: FloatArray): Int
    fun qrC(m: Int, n: Int, qa: DoubleArray, lda: Int, r: DoubleArray): Int

    fun plu(m: Int, n: Int, a: FloatArray, lda: Int, ipiv: IntArray): Int
    fun plu(m: Int, n: Int, a: DoubleArray, lda: Int, ipiv: IntArray): Int
    fun pluC(m: Int, n: Int, a: FloatArray, lda: Int, ipiv: IntArray): Int
    fun pluC(m: Int, n: Int, a: DoubleArray, lda: Int, ipiv: IntArray): Int

    fun svd(m: Int, n: Int, a: FloatArray, lda: Int, s: FloatArray, u: FloatArray, ldu: Int, vt: FloatArray, ldvt: Int): Int
    fun svd(m: Int, n: Int, a: DoubleArray, lda: Int, s: DoubleArray, u: DoubleArray, ldu: Int, vt: DoubleArray, ldvt: Int): Int
    fun svdC(m: Int, n: Int, a: FloatArray, lda: Int, s: FloatArray, u: FloatArray, ldu: Int, vt: FloatArray, ldvt: Int): Int
    fun svdC(m: Int, n: Int, a: DoubleArray, lda: Int, s: DoubleArray, u: DoubleArray, ldu: Int, vt: DoubleArray, ldvt: Int): Int

    /**
     * @param n number of rows and columns of the matrix [a]
     * @param a square matrix, real in [eig] and complex in [eigC]
     * @param w eigenvalues, complex: 2 * [n] elements
     * @param computeV 'V' to compute right eigenvectors into [vr], 'N' to skip them
     * @param vr complex right eigenvectors in columns: 2 * [n] * [n] elements, or `null` when [computeV] is 'N'
     * @return int:
     * = 0 - successful exit
     * < 0 - if number = -i, the i-th argument of LAPACKE_?geev had an illegal value; -5 means [a] contains NaN
     * > 0 - the QR algorithm failed to compute all the eigenvalues
     */
    fun eig(n: Int, a: FloatArray, w: FloatArray, computeV: Char, vr: FloatArray?): Int
    fun eig(n: Int, a: DoubleArray, w: DoubleArray, computeV: Char, vr: DoubleArray?): Int
    fun eigC(n: Int, a: FloatArray, w: FloatArray, computeV: Char, vr: FloatArray?): Int
    fun eigC(n: Int, a: DoubleArray, w: DoubleArray, computeV: Char, vr: DoubleArray?): Int

    /**
     * @param n
     * @param nrhs
     * @param a
     * @param lda
     * @param b
     * @param ldb
     * @return
     */
    fun solve(n: Int, nrhs: Int, a: FloatArray, lda: Int, b: FloatArray, ldb: Int): Int
    fun solve(n: Int, nrhs: Int, a: DoubleArray, lda: Int, b: DoubleArray, ldb: Int): Int
    fun solveC(n: Int, nrhs: Int, a: FloatArray, lda: Int, b: FloatArray, ldb: Int): Int
    fun solveC(n: Int, nrhs: Int, a: DoubleArray, lda: Int, b: DoubleArray, ldb: Int): Int


    /**
     * @param transA transposed matrix [a]
     * @param offsetA offset of the matrix [a]
     * @param a first matrix
     * @param m number of rows of the matrix [a] and of the matrix [c]
     * @param k number of columns of the matrix [a] and number of rows of the matrix [b]
     * @param lda first dimension of the matrix [a]
     * @param transB transposed matrix [b]
     * @param offsetB offset of the matrix [b]
     * @param b second matrix
     * @param n number of columns of the matrix [b] and of the matrix [c]
     * @param ldb first dimension of the matrix [b]
     * @param c matrix of result
     */
    fun dotMM(transA: Boolean, offsetA: Int, a: FloatArray, m: Int, k: Int, lda: Int, transB: Boolean, offsetB: Int, b: FloatArray, n: Int, ldb: Int, c: FloatArray)
    fun dotMM(transA: Boolean, offsetA: Int, a: DoubleArray, m: Int, k: Int, lda: Int, transB: Boolean, offsetB: Int, b: DoubleArray, n: Int, ldb: Int, c: DoubleArray)
    fun dotMMC(transA: Boolean, offsetA: Int, a: FloatArray, m: Int, k: Int, lda: Int, transB: Boolean, offsetB: Int, b: FloatArray, n: Int, ldb: Int, c: FloatArray)
    fun dotMMC(transA: Boolean, offsetA: Int, a: DoubleArray, m: Int, k: Int, lda: Int, transB: Boolean, offsetB: Int, b: DoubleArray, n: Int, ldb: Int, c: DoubleArray)

    /**
     * @param transA transposed matrix [a]
     * @param offsetA offset of the matrix [a]
     * @param a first matrix
     * @param m number of rows of the matrix [a]
     * @param n number of columns of the matrix [a]
     * @param lda first dimension of the matrix [a]
     * @param x vector
     * @param y vector
     */
    fun dotMV(transA: Boolean, offsetA: Int, a: FloatArray, m: Int, n: Int, lda: Int, offsetX: Int, x: FloatArray, incX: Int, y: FloatArray)
    fun dotMV(transA: Boolean, offsetA: Int, a: DoubleArray, m: Int, n: Int, lda: Int, offsetX: Int, x: DoubleArray, incX: Int, y: DoubleArray)
    fun dotMVC(transA: Boolean, offsetA: Int, a: FloatArray, m: Int, n: Int, lda: Int, offsetX: Int, x: FloatArray, incX: Int, y: FloatArray)
    fun dotMVC(transA: Boolean, offsetA: Int, a: DoubleArray, m: Int, n: Int, lda: Int, offsetX: Int, x: DoubleArray, incX: Int, y: DoubleArray)

    /**
     * @param n size of vectors
     * @param x first vector
     * @param incX stride of the vector [x]
     * @param y second vector
     * @param incY stride of the vector [y]
     */
    fun dotVV(n: Int, offsetX: Int, x: FloatArray, incX: Int, offsetY: Int, y: FloatArray, incY: Int): Float
    fun dotVV(n: Int, offsetX: Int, x: DoubleArray, incX: Int, offsetY: Int, y: DoubleArray, incY: Int): Double
    fun dotVVC(n: Int, offsetX: Int, x: FloatArray, incX: Int, offsetY: Int, y: FloatArray, incY: Int): ComplexFloat
    fun dotVVC(n: Int, offsetX: Int, x: DoubleArray, incX: Int, offsetY: Int, y: DoubleArray, incY: Int): ComplexDouble

    fun setNumThreads(n: Int)
    fun getNumThreads(): Int
}
