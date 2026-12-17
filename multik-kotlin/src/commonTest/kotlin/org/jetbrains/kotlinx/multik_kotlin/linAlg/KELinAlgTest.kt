package org.jetbrains.kotlinx.multik_kotlin.linAlg

import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.linalg.Norm
import org.jetbrains.kotlinx.multik.api.linalg.norm
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.kotlin.linalg.KELinAlg
import org.jetbrains.kotlinx.multik.kotlin.linalg.KELinAlgEx
import org.jetbrains.kotlinx.multik.kotlin.linalg.schur
import org.jetbrains.kotlinx.multik.ndarray.complex.Complex
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.Dim2
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.rangeTo
import org.jetbrains.kotlinx.multik.ndarray.operations.map
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

private val floatingTypes = listOf(
    DataType.FloatDataType, DataType.DoubleDataType, DataType.ComplexFloatDataType, DataType.ComplexDoubleDataType
)

class KELinAlgTest {

    // --- dot ---

    @Test
    fun testDotOfEachType() {
        for (dtype in DataType.entries) {
            val a = matrixOf<Any>(dtype, 2, 3) { i, j -> ComplexDouble(2.0 * i - j, i + j - 1.0) }
            val b = matrixOf<Any>(dtype, 3, 4) { i, j -> ComplexDouble(i - 2.0 * j + 3, j - i.toDouble()) }
            val x = vectorOf<Any>(dtype, 3) { ComplexDouble(it - 1.0, 2.0 - it) }
            val y = vectorOf<Any>(dtype, 3) { ComplexDouble(3.0 - 2 * it, it + 1.0) }

            assertEquals(dtype, dotMM(a, b).dtype)
            assertSameRows(a.rows() * b.rows(), dotMM(a, b).rows(), "$dtype: matrix dot matrix")
            assertSameRows(a.rows() * x.column(), dotMV(a, x).column(), "$dtype: matrix dot vector")
            assertSameRows(x.row() * y.column(), listOf(listOf(complex(dotVV(x, y)))), "$dtype: vector dot vector")
        }
    }

    @Test
    fun testDotOfLongRows() {
        for (dtype in DataType.entries) {
            val a = matrixOf<Any>(dtype, 3, 5) { i, j -> ComplexDouble((i + 2 * j) % 5 - 2.0, (2 * i + j) % 3 - 1.0) }
            val b = matrixOf<Any>(dtype, 5, 17) { i, j -> ComplexDouble((3 * i + j) % 5 - 2.0, (i + 3 * j) % 3 - 1.0) }
            val x = vectorOf<Any>(dtype, 17) { ComplexDouble(it % 4 - 1.0, it % 3 - 1.0) }
            val y = vectorOf<Any>(dtype, 17) { ComplexDouble(2.0 - it % 5, it % 2 - 1.0) }
            val evenA = a[0..2, 0..3]
            val evenB = b[0..3, 0..15]

            assertSameRows(a.rows() * b.rows(), dotMM(a, b).rows(), "$dtype: 3x5 dot 5x17")
            assertSameRows(evenA.rows() * evenB.rows(), dotMM(evenA, evenB).rows(), "$dtype: 3x4 dot 4x16")
            assertSameRows(b.rows() * x.column(), dotMV(b, x).column(), "$dtype: matrix dot vector")
            assertSameRows(x.row() * y.column(), listOf(listOf(complex(dotVV(x, y)))), "$dtype: vector dot vector")
        }
    }

    @Test
    fun testDotOfBytesAndShortsWrapsAround() {
        val bytes = mk.ndarray(mk[mk[100.toByte(), 100.toByte()]])
        assertEquals(mk.ndarray(mk[mk[20_000.toByte()]]), KELinAlgEx.dotMM(bytes, bytes.transpose()))
        val shorts = mk.ndarray(mk[mk[300.toShort(), 300.toShort()]])
        assertEquals(mk.ndarray(mk[mk[180_000.toShort()]]), KELinAlgEx.dotMM(shorts, shorts.transpose()))
    }

    @Test
    fun testDotOfViews() {
        for (dtype in DataType.entries) {
            val base = matrixOf<Any>(dtype, 5, 6) { i, j ->
                ComplexDouble((3 * i + 5 * j) % 7 - 3.0, (2 * i + j) % 5 - 2.0)
            }
            val views = mapOf(
                "transposed" to base.transpose(),
                "block" to base[1..3, 2..5],
                "stepped" to base[0..4..2, 0..5..3],
            )
            for ((name, view) in views) {
                val (rows, cols) = view.shape
                val left = matrixOf<Any>(dtype, 2, rows) { i, j ->
                    ComplexDouble((i + j) % 3 - 1.0, (i + 2 * j) % 3 - 1.0)
                }
                val right = matrixOf<Any>(dtype, cols, 2) { i, j ->
                    ComplexDouble((2 * i + j) % 3 - 1.0, (i + j) % 3 - 1.0)
                }
                val strided = right[0..cols - 1, 1]
                val case = "$dtype, $name"

                assertSameRows(view.rows() * right.rows(), dotMM(view, right).rows(), "$case: view dot matrix")
                assertSameRows(left.rows() * view.rows(), dotMM(left, view).rows(), "$case: matrix dot view")
                assertSameRows(
                    view.rows() * view.transpose().rows(), dotMM(view, view.transpose()).rows(),
                    "$case: view dot its transpose"
                )
                assertSameRows(view.rows() * strided.column(), dotMV(view, strided).column(), "$case: view dot vector")
                assertSameRows(
                    view[0].row() * strided.column(), listOf(listOf(complex(dotVV(view[0], strided)))),
                    "$case: vector dot vector"
                )
            }
        }
    }

    @Test
    fun testDotOfElementsNearOverflowAddsInOrder() {
        for (dtype in floatingTypes) {
            val large = if (dtype.isSinglePrecision) 3e38 else 1.7e308
            val x = vectorOf<Any>(dtype, 4) { ComplexDouble(listOf(-large, 0.0, large, large)[it]) }
            val y = vectorOf<Any>(dtype, 4) { ComplexDouble.one }
            val a = matrixOf<Any>(dtype, 1, 4) { _, j -> complex(x[j]) }
            val b = matrixOf<Any>(dtype, 4, 12) { _, _ -> ComplexDouble.one }

            assertSameRows(a.rows() * b.rows(), dotMM(a, b).rows(), "$dtype: matrix dot matrix")
            assertSameRows(a.rows() * y.column(), dotMV(a, y).column(), "$dtype: matrix dot vector")
            assertSameRows(x.row() * y.column(), listOf(listOf(complex(dotVV(x, y)))), "$dtype: vector dot vector")
        }
    }

    // --- norm ---

    @Test
    fun testNorm() {
        val a = mk.ndarray(mk[mk[1.0, -2.0, 3.0], mk[-4.0, 5.0, -6.0]])
        assertEquals(9.0, KELinAlgEx.norm(a, Norm.N1))
        assertEquals(15.0, KELinAlgEx.norm(a, Norm.Inf))
        assertEquals(6.0, KELinAlgEx.norm(a, Norm.Max))
        assertEquals(sqrt(91.0), KELinAlgEx.norm(a, Norm.Fro), 1e-14)

        val f = a.toType<Float>()
        assertEquals(9f, KELinAlgEx.normF(f, Norm.N1))
        assertEquals(15f, KELinAlgEx.normF(f, Norm.Inf))
        assertEquals(6f, KELinAlgEx.normF(f, Norm.Max))
        assertEquals(sqrt(91f), KELinAlgEx.normF(f, Norm.Fro), 1e-5f)
    }

    @Test
    fun testNormOfViews() {
        val random = Random(64)
        val base = mk.d2array(5, 7) { random.nextDouble(-1.0, 1.0) }
        val views = listOf<(D2Array<*>) -> MultiArray<*, D2>>(
            { it.transpose() }, { it[1..3, 2..6] }, { it[1..3, 2..6].transpose() }, { it[0..4..2, 0..6..3] }
        )
        for (view in views) for (norm in Norm.entries) {
            @Suppress("UNCHECKED_CAST")
            val double = view(base) as MultiArray<Double, D2>
            @Suppress("UNCHECKED_CAST")
            val float = view(base.toType<Float>()) as MultiArray<Float, D2>
            val message = "$norm of a view of shape ${double.shape.toList()} and strides ${double.strides.toList()}"
            assertEquals(KELinAlgEx.norm(double.deepCopy(), norm), KELinAlgEx.norm(double, norm), 1e-13, message)
            assertEquals(KELinAlgEx.normF(float.deepCopy(), norm), KELinAlgEx.normF(float, norm), 1e-5f, message)
        }
    }

    @Test
    fun testNormOfMatrixWithNaNIsNaN() {
        val a = mk.ndarray(mk[mk[1.0, 2.0, 3.0], mk[4.0, Double.NaN, 6.0]])
        for (norm in Norm.entries) {
            assertTrue(KELinAlgEx.norm(a, norm).isNaN(), "$norm")
            assertTrue(KELinAlgEx.normF(a.toType<Float>(), norm).isNaN(), "$norm of floats")
        }
    }

    @Test
    fun testFrobeniusNormOfLargeAndSmallElements() {
        assertEquals(5e200, KELinAlgEx.norm(mk.ndarray(mk[mk[3e200, 4e200]]), Norm.Fro), 5e186)
        assertEquals(5e-200, KELinAlgEx.norm(mk.ndarray(mk[mk[3e-200, 4e-200]]), Norm.Fro), 5e-214)
        assertEquals(5e30f, KELinAlgEx.normF(mk.ndarray(mk[mk[3e30f, 4e30f]]), Norm.Fro), 5e24f)
        assertEquals(5e-30f, KELinAlgEx.normF(mk.ndarray(mk[mk[3e-30f, 4e-30f]]), Norm.Fro), 5e-36f)
    }

    @Test
    fun testNormOfVector() {
        val vector = mk.ndarray(mk[1.1, 0.0, 3.2, 2.3, 5.0])

        assertEquals(6.460650122085238, mk.linalg.norm(vector, Norm.Fro), 1e-14)
        assertEquals(11.600000000000001, mk.linalg.norm(vector, Norm.Inf), 1e-14)
        assertEquals(5.0, mk.linalg.norm(vector, Norm.N1))
        assertEquals(5.0, mk.linalg.norm(vector, Norm.Max))
    }

    // --- plu ---

    @Test
    fun testPlu() {
        val random = Random(256)
        for (dtype in floatingTypes) for ((rows, cols) in listOf(1 to 1, 5 to 5, 6 to 3, 3 to 6, 24 to 24)) {
            val a = randomMatrix<Any>(dtype, rows, cols, random)
            assertPlu("$dtype ${rows}x$cols", a, plu(a), tolerance(dtype))
        }
    }

    @Test
    fun testPluOfSingularMatrix() {
        for (dtype in floatingTypes) {
            val zeroColumn = matrixOf<Any>(dtype, 3, 3) { i, j ->
                if (j == 0) ComplexDouble(-0.0, 0.0) else ComplexDouble(i + 2.0 * j, i - j.toDouble())
            }
            assertPlu("$dtype with a zero column", zeroColumn, plu(zeroColumn), tolerance(dtype))
            val zero = matrixOf<Any>(dtype, 3, 2) { _, _ -> ComplexDouble.zero }
            assertPlu("$dtype zero", zero, plu(zero), 0.0)
        }
    }

    /**
     * A = P·L·U: P permutes rows, L is unit lower triangular with the multipliers of partial pivoting, U is upper
     * triangular.
     */
    private fun assertPlu(
        case: String, a: MultiArray<*, D2>, plu: Triple<MultiArray<*, D2>, MultiArray<*, D2>, MultiArray<*, D2>>,
        tolerance: Double
    ) {
        val (rows, cols) = a.shape
        val k = min(rows, cols)
        val (p, l, u) = plu
        assertContentEquals(intArrayOf(rows, rows), p.shape, "$case: shape of P")
        assertContentEquals(intArrayOf(rows, k), l.shape, "$case: shape of L")
        assertContentEquals(intArrayOf(k, cols), u.shape, "$case: shape of U")

        val pRows = p.rows()
        val lRows = l.rows()
        val uRows = u.rows()
        assertSameRows(identityRows(rows), pRows * pRows.conjugateTranspose(), "$case: P is not a permutation")
        assertTrue(pRows.all { row -> row.all { it.im == 0.0 && (it.re == 0.0 || it.re == 1.0) } }, "$case: P")
        for (i in 0 until rows) for (j in 0 until k) {
            val x = lRows[i][j]
            when {
                j > i -> assertTrue(x.re == 0.0 && x.im == 0.0, "$case: L[$i, $j] = $x is above the diagonal")
                j == i -> assertTrue(x.re == 1.0 && x.im == 0.0, "$case: L[$i, $i] = $x")
                else -> assertTrue(
                    hypot(x.re, x.im) <= sqrt(2.0) + tolerance, "$case: L[$i, $j] = $x is not from a pivot"
                )
            }
        }
        for (i in 0 until k) for (j in 0 until i) {
            val x = uRows[i][j]
            assertTrue(x.re == 0.0 && x.im == 0.0, "$case: U[$i, $j] = $x is below the diagonal")
        }
        val error = maxDifference(pRows * (lRows * uRows), a.rows())
        assertTrue(error <= tolerance, "$case: max |PLU - A| = $error")
    }

    // --- solve, inv ---

    @Test
    fun testSolve() {
        val random = Random(512)
        for (dtype in floatingTypes) for (n in listOf(1, 2, 7, 20)) {
            val a = wellConditioned(dtype, n, random)
            val case = "$dtype ${n}x$n"

            val b = randomMatrix<Any>(dtype, n, 3, random)
            val x = solve(a, b)
            assertContentEquals(intArrayOf(n, 3), x.shape, case)
            assertClose(b.rows(), a.rows() * x.rows(), tolerance(dtype), "$case: A·X")

            val c = b[0..n - 1, 1]
            val y = solve(a, c)
            assertContentEquals(intArrayOf(n), y.shape, case)
            assertClose(c.column(), a.rows() * y.column(), tolerance(dtype), "$case: A·x")
        }
    }

    @Test
    fun testSolveOfIntegerSystem() {
        val x = KELinAlgEx.solve(mk.ndarray(mk[mk[2, 1], mk[1, 3]]), mk.ndarray(mk[3, 5]))
        assertClose(listOf(listOf(ComplexDouble(0.8), ComplexDouble(1.4))), x.row(), 1e-15, "x")
    }

    @Test
    fun testSolveOfTransposedMatrix() {
        val a = wellConditioned(DataType.DoubleDataType, 6, Random(1024)).transpose()
        val b = randomMatrix<Any>(DataType.DoubleDataType, 6, 2, Random(2048))
        assertClose(b.rows(), a.rows() * solve(a, b).rows(), 1e-10, "A·X")
    }

    @Test
    fun testSolveOfAWellConditionedMatrixWithSmallEntries() {
        val a = mk.ndarray(mk[mk[2e-8, 1e-8], mk[1e-8, 3e-8]])
        val b = mk.ndarray(mk[4e-8, 7e-8])
        val x = listOf(listOf(ComplexDouble(1.0), ComplexDouble(2.0)))

        assertClose(x, KELinAlgEx.solve(a, b).row(), 1e-12, "Double")
        assertClose(x, KELinAlgEx.solveF(a.toType<Float>(), b.toType<Float>()).row(), 1e-5, "Float")
        val complexDouble = KELinAlgEx.solveC(a.toType<ComplexDouble>(), b.toType<ComplexDouble>())
        assertClose(x, complexDouble.row(), 1e-12, "ComplexDouble")
        val complexFloat = KELinAlgEx.solveC(a.toType<ComplexFloat>(), b.toType<ComplexFloat>())
        assertClose(x, complexFloat.row(), 1e-5, "ComplexFloat")
    }

    @Test
    fun testSolveOfMatrixWithElementsNearOverflowOrUnderflow() {
        val ones = listOf(List(2) { ComplexDouble.one })
        for (dtype in floatingTypes) {
            val scales =
                if (dtype.isSinglePrecision) listOf(7.5e37f, 2e-40f).map { it.toDouble() } else listOf(4e307, 1e-310)
            for (scale in scales) {
                val a = matrixOf<Any>(dtype, 2, 2) { i, j ->
                    (if (i == j) ComplexDouble(3.0, 2.0 - 4 * i) else ComplexDouble.one) * scale
                }
                val b = vectorOf<Any>(dtype, 2) { ComplexDouble(4.0, 2.0 - 4 * it) * scale }
                assertClose(ones, solve(a, b).row(), tolerance(dtype), "$dtype scaled by $scale")
            }
        }
    }

    @Test
    fun testInv() {
        val random = Random(4096)
        for (dtype in floatingTypes) for (n in listOf(1, 2, 7, 20)) {
            val a = wellConditioned(dtype, n, random)
            val inverse = inv(a)
            assertEquals(dtype, inverse.dtype)
            assertClose(identityRows(n), a.rows() * inverse.rows(), tolerance(dtype), "$dtype ${n}x$n: A·inv(A)")
        }
    }

    @Test
    fun testInvOfIntegerMatrix() {
        val a = mk.ndarray(mk[mk[2, 1, 1], mk[1, 3, 2], mk[1, 0, 0]])
        val inverse = KELinAlgEx.inv(a)
        assertEquals(DataType.DoubleDataType, inverse.dtype)
        assertClose(identityRows(3), a.rows() * inverse.rows(), 1e-14, "A·inv(A)")
    }

    // --- qr ---

    @Test
    fun testReducedQrDouble() {
        val random = Random(216)
        assertReducedQr({ m, n -> mk.d2array(m, n) { random.nextDouble() } }, 1e-10) { KELinAlgEx.qr(it) }
    }

    @Test
    fun testReducedQrFloat() {
        val random = Random(216)
        assertReducedQr({ m, n -> mk.d2array(m, n) { random.nextFloat() } }, 1e-4) { KELinAlgEx.qrF(it) }
    }

    @Test
    fun testReducedQrComplexFloat() {
        val random = Random(216)
        assertReducedQr(
            { m, n -> mk.d2array(m, n) { ComplexFloat(random.nextFloat(), random.nextFloat()) } }, 1e-4
        ) { KELinAlgEx.qrC(it) }
    }

    @Test
    fun testReducedQrComplexDouble() {
        val random = Random(216)
        assertReducedQr(
            { m, n -> mk.d2array(m, n) { ComplexDouble(random.nextDouble(), random.nextDouble()) } }, 1e-10
        ) { KELinAlgEx.qrC(it) }
    }

    @Test
    fun testQrComplexDoubleRealDiagonal() {
        fun c(re: Double, im: Double = 0.0) = ComplexDouble(re, im)
        for (s in listOf(1.0, 1e-200)) {
            val (q, r) = KELinAlgEx.qrC(mk.ndarray(mk[mk[c(3 * s, 4 * s), c(5 * s)], mk[c(0.0), c(0.0, 4 * s)]]))
            assertClose(listOf(listOf(c(-0.6, -0.8), c(0.0)), listOf(c(0.0), c(0.0, -1.0))), q.rows(), 1e-12, "Q")
            assertClose(listOf(listOf(c(-5.0), c(-3.0, 4.0)), listOf(c(0.0), c(-4.0))), r.rows() / s, 1e-12, "R")
        }
    }

    @Test
    fun testQrComplexFloatRealDiagonal() {
        fun c(re: Float, im: Float = 0f) = ComplexFloat(re, im)
        fun d(re: Double, im: Double = 0.0) = ComplexDouble(re, im)
        for (s in listOf(1f, 1e-30f)) {
            val (q, r) = KELinAlgEx.qrC(mk.ndarray(mk[mk[c(3 * s, 4 * s), c(5 * s)], mk[c(0f), c(0f, 4 * s)]]))
            assertClose(listOf(listOf(d(-0.6, -0.8), d(0.0)), listOf(d(0.0), d(0.0, -1.0))), q.rows(), 1e-5, "Q")
            val scaledR = r.map { it / s }.rows()
            assertClose(listOf(listOf(d(-5.0), d(-3.0, 4.0)), listOf(d(0.0), d(-4.0))), scaledR, 1e-5, "R")
        }
    }

    @Test
    fun testQrOfRankDeficientMatrix() {
        for (dtype in floatingTypes) {
            val ones = matrixOf<Any>(dtype, 4, 3) { _, _ -> ComplexDouble.one }
            val (q, r) = qr(ones)
            assertReducedQr("$dtype ones", ones, q, r, tolerance(dtype))

            val zeroColumn = matrixOf<Any>(dtype, 3, 3) { i, j ->
                if (j == 0) ComplexDouble.zero else ComplexDouble(i + 2.0 * j, i - j.toDouble())
            }
            val (q0, r0) = qr(zeroColumn)
            assertReducedQr("$dtype with a zero column", zeroColumn, q0, r0, tolerance(dtype))
        }
    }

    @Test
    fun testQrOfMatrixWithLargeOrSmallElements() {
        val random = Random(8192)
        for (dtype in floatingTypes) {
            for (scale in extremeScales(dtype)) {
                val a = matrixOf<Any>(dtype, 5, 4) { _, _ ->
                    ComplexDouble(scale * random.nextDouble(-1.0, 1.0), scale * random.nextDouble(-1.0, 1.0))
                }
                val (q, r) = qr(a)
                assertReducedQr("$dtype scaled by $scale", a, q, r, tolerance(dtype), scale)
            }
        }
    }

    // --- eigVals, schur ---

    @Test
    fun testEigValsOfSmallMatrices() {
        fun c(re: Double, im: Double = 0.0) = ComplexDouble(re, im)
        val triangular = listOf(
            listOf(c(1.0), c(4.0), c(-5.0)), listOf(c(0.0), c(-2.0), c(6.0)), listOf(c(0.0), c(0.0), c(3.0))
        )
        val rotation = listOf(listOf(c(0.0), c(-1.0)), listOf(c(1.0), c(0.0)))
        val companion = listOf(
            listOf(c(0.0), c(0.0), c(6.0)), listOf(c(1.0), c(0.0), c(-11.0)), listOf(c(0.0), c(1.0), c(6.0))
        )
        val symmetric = listOf(listOf(c(2.0), c(1.0)), listOf(c(1.0), c(2.0)))
        val cases = listOf(
            Triple("triangular", triangular, listOf(c(1.0), c(-2.0), c(3.0))),
            Triple("rotation", rotation, listOf(c(0.0, 1.0), c(0.0, -1.0))),
            Triple("companion", companion, listOf(c(1.0), c(2.0), c(3.0))),
            Triple("symmetric", symmetric, listOf(c(1.0), c(3.0))),
            Triple("1x1", listOf(listOf(c(7.0))), listOf(c(7.0))),
        )
        for (dtype in floatingTypes + DataType.IntDataType) for ((name, rows, spectrum) in cases) {
            val a = matrixOf<Any>(dtype, rows.size, rows.size) { i, j -> rows[i][j] }
            assertSpectrum(spectrum, eigVals(a), tolerance(dtype), "$dtype $name")
        }

        val complex = listOf(listOf(c(1.0, 1.0), c(2.0, -1.0)), listOf(c(0.0, 1.0), c(1.0, -1.0)))
        // trace 2, determinant (1 + i)(1 - i) - (2 - i)·i = 1 - 2i: the roots of x² - 2x + 1 - 2i are 1 ± (1 + i)
        for (dtype in listOf(DataType.ComplexFloatDataType, DataType.ComplexDoubleDataType)) {
            val a = matrixOf<Any>(dtype, 2, 2) { i, j -> complex[i][j] }
            assertSpectrum(listOf(c(2.0, 1.0), c(0.0, -1.0)), eigVals(a), tolerance(dtype), "$dtype complex")
        }
    }

    @Test
    fun testEigValsOfDenseRealMatrix() {
        val n = 30
        val q = KELinAlgEx.qr(randomMatrix<Double>(DataType.DoubleDataType, n, n, Random(16384))).first.rows()
        // 2×2 blocks [[a, -b], [b, a]] on the diagonal have the eigenvalues a ± b·i
        val spectrum = List(n) { ComplexDouble(it / 2 - 7.0, if (it % 2 == 0) 1.0 + it / 4 else -1.0 - it / 4) }
        val blocks = List(n) { i ->
            List(n) { j ->
                when {
                    i == j -> ComplexDouble(spectrum[i].re)
                    i / 2 == j / 2 -> ComplexDouble(if (i > j) spectrum[j].im else -spectrum[i].im)
                    else -> ComplexDouble.zero
                }
            }
        }
        val rows = q * blocks * q.conjugateTranspose()
        for (dtype in listOf(DataType.FloatDataType, DataType.DoubleDataType)) {
            val a = matrixOf<Any>(dtype, n, n) { i, j -> rows[i][j] }
            assertSpectrum(spectrum, eigVals(a), 100 * tolerance(dtype), "$dtype")
        }
    }

    @Test
    fun testEigValsOfDenseComplexMatrix() {
        val n = 30
        val random = Random(32768)
        val q = KELinAlgEx.qrC(randomMatrix<ComplexDouble>(DataType.ComplexDoubleDataType, n, n, random)).first.rows()
        val spectrum = List(n) { ComplexDouble(it - 14.0, (it % 5) * 2.0 - 3.0) }
        val triangular = List(n) { i ->
            List(n) { j ->
                when {
                    i == j -> spectrum[i]
                    i < j -> ComplexDouble(random.nextDouble(-0.3, 0.3), random.nextDouble(-0.3, 0.3))
                    else -> ComplexDouble.zero
                }
            }
        }
        val rows = q * triangular * q.conjugateTranspose()
        for (dtype in listOf(DataType.ComplexFloatDataType, DataType.ComplexDoubleDataType)) {
            val a = matrixOf<Any>(dtype, n, n) { i, j -> rows[i][j] }
            assertSpectrum(spectrum, eigVals(a), 100 * tolerance(dtype), "$dtype")
        }
    }

    @Test
    fun testEigValsOfMatrixWithLargeOrSmallElements() {
        val companion = listOf(listOf(0.0, 0.0, 6.0), listOf(1.0, 0.0, -11.0), listOf(0.0, 1.0, 6.0))
        for (dtype in floatingTypes) {
            for (scale in extremeScales(dtype)) {
                val a = matrixOf<Any>(dtype, 3, 3) { i, j -> ComplexDouble(scale * companion[i][j]) }
                val spectrum = listOf(1.0, 2.0, 3.0).map { ComplexDouble(scale * it) }
                assertSpectrum(spectrum, eigVals(a), scale * 10 * tolerance(dtype), "$dtype scaled by $scale")
            }
        }
    }

    @Test
    fun testEigValsOfEmptyMatrixReturnsEmptyArray() {
        assertEquals(0, KELinAlgEx.eigVals(mk.zeros<Double>(0, 0)).size)
    }

    @Test
    fun testSchurDecomposition() {
        val random = Random(65536)
        val complex = DataType.ComplexDoubleDataType
        val cases = listOf(
            "1x1" to randomMatrix<Any>(complex, 1, 1, random),
            "2x2" to randomMatrix(complex, 2, 2, random),
            "dense complex" to randomMatrix(complex, 30, 30, random),
            "dense real" to randomMatrix(DataType.DoubleDataType, 30, 30, random),
            "block triangular" to matrixOf(complex, 8, 8) { i, j ->
                if (i >= 4 && j < 4) ComplexDouble.zero
                else ComplexDouble(random.nextDouble(-1.0, 1.0), random.nextDouble(-1.0, 1.0))
            },
        )
        val tolerance = tolerance(complex)
        for ((name, a) in cases) {
            val n = a.shape[0]
            val (z, t) = schur(a)
            val zRows = z.rows()
            val tRows = t.rows()
            for (i in 0 until n) for (j in 0 until i) {
                val x = tRows[i][j]
                assertTrue(x.re == 0.0 && x.im == 0.0, "$name: T[$i, $j] = $x is below the diagonal")
            }
            assertClose(identityRows(n), zRows.conjugateTranspose() * zRows, tolerance, "$name: Z^H Z")
            assertClose(a.rows(), zRows * tRows * zRows.conjugateTranspose(), tolerance, "$name: Z T Z^H")
            assertSpectrum(List(n) { tRows[it][it] }, eigVals(a), tolerance, "$name: diagonal of T")
        }

        val (z, t) = schur(mk.zeros<Double>(0, 0))
        assertContentEquals(intArrayOf(0, 0), z.shape)
        assertContentEquals(intArrayOf(0, 0), t.shape)
    }

    /** Each expected eigenvalue has its own computed one within [tolerance]. */
    private fun assertSpectrum(
        expected: List<ComplexDouble>, actual: MultiArray<*, D1>, tolerance: Double, case: String
    ) {
        assertEquals(expected.size, actual.size, "$case: number of eigenvalues")
        val rest = actual.row().single().toMutableList()
        for (value in expected) {
            val nearest = rest.indices.minBy { hypot(rest[it].re - value.re, rest[it].im - value.im) }
            val distance = hypot(rest[nearest].re - value.re, rest[nearest].im - value.im)
            assertTrue(distance <= tolerance, "$case: no eigenvalue at $value, the nearest one is ${rest[nearest]}")
            rest.removeAt(nearest)
        }
    }

    // --- pow ---

    @Test
    fun testMatrixPow() {
        val random = Random(42)
        val mat = mk.d2array(5, 5) { random.nextInt(-1, 2) }
        for (n in 0..9) {
            for (a in listOf(mat, mat.transpose(), mat[1..4, 0..3])) {
                var expected = mk.identity<Int>(a.shape[0])
                repeat(n) { expected = KELinAlgEx.dotMM(expected, a) }
                assertEquals(expected, KELinAlg.pow(a, n))
            }
        }
    }

    // --- empty matrices ---

    @Test
    fun testEmptyMatrices() {
        val empty = mk.zeros<Double>(0, 0)
        val noRows = mk.zeros<Double>(0, 3)
        val noColumns = mk.zeros<Double>(3, 0)

        assertContentEquals(intArrayOf(0, 0), KELinAlgEx.dotMM(noRows, noColumns).shape)
        assertEquals(mk.zeros<Double>(3, 3), KELinAlgEx.dotMM(noColumns, noRows))
        for (norm in Norm.entries) assertEquals(0.0, KELinAlgEx.norm(noRows, norm), "$norm")

        val (p, l, u) = KELinAlgEx.plu(noColumns)
        assertEquals(mk.identity<Double>(3), p)
        assertContentEquals(intArrayOf(3, 0), l.shape)
        assertContentEquals(intArrayOf(0, 0), u.shape)
        val (q, r) = KELinAlgEx.qr(noRows)
        assertContentEquals(intArrayOf(0, 0), q.shape)
        assertContentEquals(intArrayOf(0, 3), r.shape)

        assertContentEquals(intArrayOf(0, 0), KELinAlgEx.inv(empty).shape)
        assertContentEquals(intArrayOf(0, 2), KELinAlgEx.solve(empty, mk.zeros<Double>(0, 2)).shape)
    }
}

private val DataType.isSinglePrecision: Boolean
    get() = this == DataType.FloatDataType || this == DataType.ComplexFloatDataType

/** How far a result in [dtype] of a well-conditioned problem with elements of order one may be from the exact one. */
private fun tolerance(dtype: DataType): Double = if (dtype.isSinglePrecision) 1e-4 else 1e-10

/** Factors that bring the squares of the elements out of the range of [dtype]. */
private fun extremeScales(dtype: DataType): List<Double> =
    if (dtype.isSinglePrecision) listOf(1e-25, 1e25) else listOf(1e-170, 1e170)

/** A random matrix that is far from singular: its diagonal dominates. */
private fun wellConditioned(dtype: DataType, n: Int, random: Random): D2Array<Any> {
    val a = randomMatrix<Any>(dtype, n, n, random).rows()
    return matrixOf(dtype, n, n) { i, j -> if (i == j) a[i][j] + n.toDouble() else a[i][j] }
}

private fun assertSameRows(expected: Rows, actual: Rows, message: String) = assertClose(expected, actual, 0.0, message)

private fun assertClose(expected: Rows, actual: Rows, tolerance: Double, message: String) {
    assertEquals(expected.size, actual.size, "$message: number of rows")
    assertEquals(expected.firstOrNull()?.size, actual.firstOrNull()?.size, "$message: number of columns")
    val difference = maxDifference(expected, actual)
    assertTrue(difference <= tolerance, "$message: expected $expected, actual $actual")
}

// The engine functions for an array whose element type is known only at run time.

@Suppress("UNCHECKED_CAST")
private fun dotMM(a: MultiArray<*, D2>, b: MultiArray<*, D2>): MultiArray<*, D2> =
    if (a.dtype.isComplex()) {
        KELinAlgEx.dotMMComplex(a as MultiArray<Complex, D2>, b as MultiArray<Complex, D2>)
    } else {
        KELinAlgEx.dotMM(a as MultiArray<Number, D2>, b as MultiArray<Number, D2>)
    }

@Suppress("UNCHECKED_CAST")
private fun dotMV(a: MultiArray<*, D2>, b: MultiArray<*, D1>): MultiArray<*, D1> =
    if (a.dtype.isComplex()) {
        KELinAlgEx.dotMVComplex(a as MultiArray<Complex, D2>, b as MultiArray<Complex, D1>)
    } else {
        KELinAlgEx.dotMV(a as MultiArray<Number, D2>, b as MultiArray<Number, D1>)
    }

@Suppress("UNCHECKED_CAST")
private fun dotVV(a: MultiArray<*, D1>, b: MultiArray<*, D1>): Any =
    if (a.dtype.isComplex()) {
        KELinAlgEx.dotVVComplex(a as MultiArray<Complex, D1>, b as MultiArray<Complex, D1>)
    } else {
        KELinAlgEx.dotVV(a as MultiArray<Number, D1>, b as MultiArray<Number, D1>)
    }

@Suppress("UNCHECKED_CAST")
private fun plu(a: MultiArray<*, D2>): Triple<MultiArray<*, D2>, MultiArray<*, D2>, MultiArray<*, D2>> = when {
    a.dtype.isComplex() -> KELinAlgEx.pluC(a as MultiArray<Complex, D2>)
    a.dtype == DataType.FloatDataType -> KELinAlgEx.pluF(a as MultiArray<Float, D2>)
    else -> KELinAlgEx.plu(a as MultiArray<Number, D2>)
}

@Suppress("UNCHECKED_CAST")
private fun qr(a: MultiArray<*, D2>): Pair<MultiArray<*, D2>, MultiArray<*, D2>> = when {
    a.dtype.isComplex() -> KELinAlgEx.qrC(a as MultiArray<Complex, D2>)
    a.dtype == DataType.FloatDataType -> KELinAlgEx.qrF(a as MultiArray<Float, D2>)
    else -> KELinAlgEx.qr(a as MultiArray<Number, D2>)
}

@Suppress("UNCHECKED_CAST")
private fun <D : Dim2> solve(a: MultiArray<*, D2>, b: MultiArray<*, D>): MultiArray<*, D> = when {
    a.dtype.isComplex() -> KELinAlgEx.solveC(a as MultiArray<Complex, D2>, b as MultiArray<Complex, D>)
    a.dtype == DataType.FloatDataType -> KELinAlgEx.solveF(a as MultiArray<Float, D2>, b as MultiArray<Float, D>)
    else -> KELinAlgEx.solve(a as MultiArray<Number, D2>, b as MultiArray<Number, D>)
}

@Suppress("UNCHECKED_CAST")
private fun inv(a: MultiArray<*, D2>): MultiArray<*, D2> = when {
    a.dtype.isComplex() -> KELinAlgEx.invC(a as MultiArray<Complex, D2>)
    a.dtype == DataType.FloatDataType -> KELinAlgEx.invF(a as MultiArray<Float, D2>)
    else -> KELinAlgEx.inv(a as MultiArray<Number, D2>)
}

@Suppress("UNCHECKED_CAST")
private fun eigVals(a: MultiArray<*, D2>): MultiArray<*, D1> = when {
    a.dtype.isComplex() -> KELinAlgEx.eigValsC(a as MultiArray<Complex, D2>)
    a.dtype == DataType.FloatDataType -> KELinAlgEx.eigValsF(a as MultiArray<Float, D2>)
    else -> KELinAlgEx.eigVals(a as MultiArray<Number, D2>)
}
