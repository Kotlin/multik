package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.api.ExperimentalMultikApi
import org.jetbrains.kotlinx.multik.api.arange
import org.jetbrains.kotlinx.multik.api.d1array
import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.linalg.Norm
import org.jetbrains.kotlinx.multik.api.linalg.dot
import org.jetbrains.kotlinx.multik.api.linalg.inv
import org.jetbrains.kotlinx.multik.api.linalg.norm
import org.jetbrains.kotlinx.multik.api.linalg.solve
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.complex.conj
import org.jetbrains.kotlinx.multik.ndarray.complex.i
import org.jetbrains.kotlinx.multik.ndarray.complex.im
import org.jetbrains.kotlinx.multik.ndarray.complex.plus
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.Dimension
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.rangeTo
import org.jetbrains.kotlinx.multik.ndarray.data.set
import org.jetbrains.kotlinx.multik.ndarray.operations.all
import org.jetbrains.kotlinx.multik.ndarray.operations.minus
import org.jetbrains.kotlinx.multik.ndarray.operations.toList
import org.jetbrains.kotlinx.multik.ndarray.operations.toType
import org.jetbrains.kotlinx.multik.openblas.NativeTestBase
import org.jetbrains.kotlinx.multik.openblas.assertComplexFloatingNDArray
import org.jetbrains.kotlinx.multik.openblas.assertFloatingComplexNumber
import org.jetbrains.kotlinx.multik.openblas.assertFloatingNDArray
import org.jetbrains.kotlinx.multik.openblas.assertFloatingNumber
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random
import kotlin.test.Test
import kotlin.test.assertContentEquals
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class NativeLinAlgTest : NativeTestBase() {

    // --- Solve ---

    @Test
    fun `solve linear system F`() {
        // Expected values computed from Random(42) seed, 5x5 Float matrices
        val expected = mk.ndarray(
            mk[mk[4.1391945f, 1.2361444f, 4.4088345f],
                mk[-3.0071893f, 0.13484901f, -3.9121897f],
                mk[3.2885208f, -0.04077824f, 4.3054614f],
                mk[0.7955365f, 0.57545465f, 0.42709854f],
                mk[-11.024394f, -1.9956491f, -11.173507f]]
        )

        val (a, b) = data.getFloatMM(5, 5, 5, 3)

        assertFloatingNDArray(expected, NativeLinAlg.solve(a, b), epsilon = 1e5f)
    }

    @Test
    fun `solve linear system D`() {
        // Expected values computed from Random(42) seed, 5x5 Double matrices
        val expected = mk.ndarray(
            mk[mk[4.1391945, 1.2361444, 4.4088345],
                mk[-3.0071893, 0.13484901, -3.9121897],
                mk[3.2885208, -0.04077824, 4.3054614],
                mk[0.7955365, 0.57545465, 0.42709854],
                mk[-11.024394, -1.9956491, -11.173507]]
        )

        val (a, b) = data.getDoubleMM(5, 5, 5, 3)

        assertFloatingNDArray(expected, NativeLinAlg.solve(a, b), epsilon = 1e6)
    }

    @Test
    fun `solve linear system Complex`() {
        // Expected values computed from Random(42) seed, 3x3 ComplexDouble matrices
        val expected = mk.ndarray(
            mk[mk[ComplexDouble(-0.30547825, -0.61681154), ComplexDouble(0.41432816, -1.46046786),
                ComplexDouble(-0.35100211, 0.27240141)],
                mk[ComplexDouble(-0.14282777, 0.52435108), ComplexDouble(-0.14739684, 0.72480181),
                    ComplexDouble(0.75653133, -0.97962391)],
                mk[ComplexDouble(1.15623785, -0.11361717), ComplexDouble(0.65161407, 0.47386083),
                    ComplexDouble(0.51721532, 0.41166838)]]
        )

        val (a, b) = data.getComplexDoubleMM(3, 3, 3, 3)

        assertComplexFloatingNDArray(expected, NativeLinAlg.solve(a, b), epsilon = 1e8)
    }

    // --- Dot: vector ---

    @Test
    fun `simple vector dot test`() {
        val a = mk.ndarray(mk[1.0, 1.0])
        val b = mk.ndarray(mk[mk[1.0, 2.0], mk[3.0, 4.0]])

        assertEquals(3.0, b[0] dot a)
        assertEquals(7.0, b[1] dot a)
    }

    // --- Dot: matrix-matrix ---

    @Test
    fun `matrix-matrix dot test D`() {
        val expected = mk.ndarray(
            mk[mk[1.0853811780469889, 0.6321441231331913, 0.46677507285707914, 0.4892609866360924],
                mk[0.833116624067087, 0.7287671731075991, 0.7973174517659147, 0.8294695934205714],
                mk[0.5426264067593305, 0.4939259489941979, 0.5413707808847182, 0.5183069608507607],
                mk[1.048984456958365, 0.7710348889066437, 0.7189440755132327, 0.6763964597209662]]
        )

        val (matrix1, matrix2) = data.getDoubleMM(4, 3, 3, 4)

        val actual = NativeLinAlg.dot(matrix1, matrix2)
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix-matrix dot test ComplexDouble`() {
        val expected = mk.ndarray(
            mk[mk[ComplexDouble(-11.0, 79.0), ComplexDouble(-7.0, 59.0), ComplexDouble(-3.0, +39.0)],
                mk[ComplexDouble(-9.0, 111.0), ComplexDouble(-5.0, 83.0), ComplexDouble(-1.0, 55.0)],
                mk[ComplexDouble(-7.0, 143.0), ComplexDouble(-3.0, 107.0), ComplexDouble(1.0, 71.0)]]
        )

        val matrix1 = mk.ndarray(
            mk[mk[ComplexDouble(1, 2), ComplexDouble(3, 4)],
                mk[ComplexDouble(2, 3), ComplexDouble(4, 5)],
                mk[ComplexDouble(3, 4), ComplexDouble(5, 6)]]
        )
        val matrix2 = mk.ndarray(
            mk[mk[ComplexDouble(9, 8), ComplexDouble(7, 6), ComplexDouble(5, 4)],
                mk[ComplexDouble(8, 7), ComplexDouble(6, 5), ComplexDouble(4, 3)]]
        )

        val actual = NativeLinAlg.dot(matrix1, matrix2)
        assertEquals(expected, actual)
    }

    @Test
    fun `matrix-matrix dot test ComplexFloat`() {
        val expected = mk.ndarray(
            mk[mk[ComplexFloat(-11.0, 79.0), ComplexFloat(-7.0, 59.0), ComplexFloat(-3.0, +39.0)],
                mk[ComplexFloat(-9.0, 111.0), ComplexFloat(-5.0, 83.0), ComplexFloat(-1.0, 55.0)],
                mk[ComplexFloat(-7.0, 143.0), ComplexFloat(-3.0, 107.0), ComplexFloat(1.0, 71.0)]]
        )

        val matrix1 = mk.ndarray(
            mk[mk[ComplexFloat(1, 2), ComplexFloat(3, 4)],
                mk[ComplexFloat(2, 3), ComplexFloat(4, 5)],
                mk[ComplexFloat(3, 4), ComplexFloat(5, 6)]]
        )
        val matrix2 = mk.ndarray(
            mk[mk[ComplexFloat(9, 8), ComplexFloat(7, 6), ComplexFloat(5, 4)],
                mk[ComplexFloat(8, 7), ComplexFloat(6, 5), ComplexFloat(4, 3)]]
        )

        val actual = NativeLinAlg.dot(matrix1, matrix2)
        assertComplexFloatingNDArray(expected, actual, 1e-4f)
    }

    @Test
    fun testDotOfComplexWithZeroImaginaryParts() {
        val d = ComplexDouble(1 / sqrt(2.0), 0.0)
        val matrixD = mk.ndarray(mk[mk[d, -d], mk[-d, -d]])
        val productD = NativeLinAlg.dot(matrixD, matrixD.transpose().conj())
        val vectorProductD = NativeLinAlg.dot(matrixD, mk.ndarray(mk[d, d]))
        assertComplexFloatingNDArray(mk.identity(2), productD)
        assertComplexFloatingNDArray(mk.ndarray(mk[ComplexDouble.zero, -ComplexDouble.one]), vectorProductD)
        assertTrue(productD.im.all { it == 0.0 } && vectorProductD.im.all { it == 0.0 }, "$productD, $vectorProductD")

        val f = ComplexFloat(1 / sqrt(2f), 0f)
        val matrixF = mk.ndarray(mk[mk[f, -f], mk[-f, -f]])
        val productF = NativeLinAlg.dot(matrixF, matrixF.transpose().conj())
        val vectorProductF = NativeLinAlg.dot(matrixF, mk.ndarray(mk[f, f]))
        assertComplexFloatingNDArray(mk.identity(2), productF)
        assertComplexFloatingNDArray(mk.ndarray(mk[ComplexFloat.zero, -ComplexFloat.one]), vectorProductF)
        assertTrue(productF.im.all { it == 0f } && vectorProductF.im.all { it == 0f }, "$productF, $vectorProductF")
    }

    @Test
    fun `matrix-matrix dot test F`() {
        val expected = mk.ndarray(
            mk[mk[0.8819745f, 0.64614516f, 0.7936589f, 0.5490592f],
                mk[0.543343f, 0.8133113f, 0.2793616f, 1.0130367f],
                mk[0.98215795f, 0.90664136f, 0.3652947f, 1.1545719f],
                mk[0.79763675f, 0.43727058f, 0.60035574f, 0.36558864f]]
        )

        val (matrix1, matrix2) = data.getFloatMM(4, 3, 3, 4)

        val actual = NativeLinAlg.dot(matrix1, matrix2)
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix dot matrix transposed test`() {
        val (matrix1F, matrix2F) = data.getFloatMM(3, 4, 3, 4)
        val (matrix1D, matrix2D) = data.getDoubleMM(3, 4, 3, 4)

        val matrix1TF = matrix1F.transpose()
        val matrix1TFCopy = matrix1TF.deepCopy()
        val expectedF = NativeLinAlg.dot(matrix1TFCopy, matrix2F)
        val actualF = NativeLinAlg.dot(matrix1TF, matrix2F)
        assertFloatingNDArray(expectedF, actualF)


        val matrix1TD = matrix1D.transpose()
        val matrix1TDCopy = matrix1TD.deepCopy()
        val expectedD = NativeLinAlg.dot(matrix1TDCopy, matrix2D)
        val actualD = NativeLinAlg.dot(matrix1TD, matrix2D)
        assertFloatingNDArray(expectedD, actualD)

        val matrix2TF = matrix2F.transpose()
        val matrix2TFCopy = matrix2TF.deepCopy()
        val expected2F = NativeLinAlg.dot(matrix1F, matrix2TFCopy)
        val actual2F = NativeLinAlg.dot(matrix1F, matrix2TF)
        assertFloatingNDArray(expected2F, actual2F)

        val matrix2TD = matrix2D.transpose()
        val matrix2TDCopy = matrix2TD.deepCopy()
        val expected2D = NativeLinAlg.dot(matrix1D, matrix2TDCopy)
        val actual2D = NativeLinAlg.dot(matrix1D, matrix2TD)
        assertFloatingNDArray(expected2D, actual2D)
    }

    // --- Dot: matrix-vector ---

    @Test
    fun `matrix-vector dot test D`() {
        val expected = mk.ndarray(mk[0.8120680956454793, 0.676196362161166, 0.5898845530863276])

        val (matrix, vector) = data.getDoubleMV(3)

        val actual = NativeLinAlg.dot(matrix, vector)
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix-vector dot test F`() {
        val expected = mk.ndarray(mk[0.86327714f, 0.3244831f, 0.76492393f])

        val (matrix, vector) = data.getFloatMV(3)

        val actual = NativeLinAlg.dot(matrix, vector)
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix slice dot vector test F`() {
        val (matrix, vector) = data.getFloatMV(5)
        val expected = NativeLinAlg.dot(matrix[2 until 5, 0 until 3].deepCopy(), vector[(0 until 5)..2].deepCopy())
        val actual = NativeLinAlg.dot(matrix[2 until 5, 0 until 3], vector[(0 until 5)..2])
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix slice dot vector test D`() {
        val (matrix, vector) = data.getDoubleMV(5)
        val expected = NativeLinAlg.dot(matrix[2 until 5, 0 until 3].deepCopy(), vector[(0 until 5)..2].deepCopy())
        val actual = NativeLinAlg.dot(matrix[2 until 5, 0 until 3], vector[(0 until 5)..2])
        assertFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix-vector dot test ComplexDouble`() {
        val matrix = mk.ndarray(
            mk[mk[ComplexDouble(1, 2), ComplexDouble(3, 4)],
                mk[ComplexDouble(5, 6), ComplexDouble(7, 8)]]
        )
        val vector = mk.ndarray(mk[ComplexDouble(1, 0), ComplexDouble(0, 1)])

        // [1+2i, 3+4i] . [1+0i, 0+1i] = (1+2i)*1 + (3+4i)*i = 1+2i + 3i-4 = -3+5i
        // [5+6i, 7+8i] . [1+0i, 0+1i] = (5+6i)*1 + (7+8i)*i = 5+6i + 7i-8 = -3+13i
        val expected = mk.ndarray(mk[ComplexDouble(-3, 5), ComplexDouble(-3, 13)])

        val actual = NativeLinAlg.dot(matrix, vector)
        assertComplexFloatingNDArray(expected, actual)
    }

    @Test
    fun `matrix-vector dot test ComplexFloat`() {
        val matrix = mk.ndarray(
            mk[mk[ComplexFloat(1, 2), ComplexFloat(3, 4)],
                mk[ComplexFloat(5, 6), ComplexFloat(7, 8)]]
        )
        val vector = mk.ndarray(mk[ComplexFloat(1, 0), ComplexFloat(0, 1)])

        val expected = mk.ndarray(mk[ComplexFloat(-3, 5), ComplexFloat(-3, 13)])

        val actual = NativeLinAlg.dot(matrix, vector)
        assertComplexFloatingNDArray(expected, actual, 1e-4f)
    }

    // --- Dot: vector-vector ---

    @Test
    fun `vector-vector dot test F`() {
        val (vector1, vector2) = data.getFloatVV(9)

        val actual = NativeLinAlg.dot(vector1, vector2)
        assertFloatingNumber(2.883776f, actual)
    }

    @Test
    fun `vector-vector dot test D`() {
        val (vector1, vector2) = data.getDoubleVV(9)

        val actual = NativeLinAlg.dot(vector1, vector2)
        assertFloatingNumber(1.9696041133566367, actual)
    }

    @Test
    fun `vector-vector dot test ComplexFloat`() {
        val random = Random(42)
        val vector1 = mk.d1array(9) { ComplexFloat(random.nextFloat(), random.nextFloat()) }
        val vector2 = mk.d1array(9) { ComplexFloat(random.nextFloat(), random.nextFloat()) }

        val actual = NativeLinAlg.dot(vector1, vector2)
        assertFloatingComplexNumber(0.23971967f + 4.6530027f.i, actual)
    }

    @Test
    fun `vector-vector dot test ComplexDouble from float`() {
        val random = Random(42)
        val vector1 = mk.d1array(9) { ComplexDouble(1.0, 0.0) }
        val vector2 = mk.d1array(9) { ComplexDouble(random.nextFloat(), random.nextFloat()) }

        val actual = NativeLinAlg.dot(vector1, vector2)
        assertFloatingComplexNumber(4.174294710159302 + 5.029674530029297.i, actual)
    }

    @Test
    fun `vector-vector dot test ComplexDouble`() {
        val random = Random(42)
        val vector1 = mk.d1array(9) { ComplexDouble(random.nextDouble(), random.nextDouble()) }
        val vector2 = mk.d1array(9) { ComplexDouble(random.nextDouble(), random.nextDouble()) }

        val actual = NativeLinAlg.dot(vector1, vector2)
        assertFloatingComplexNumber(0.17520206558121712 + 4.552420480555579.i, actual)
    }

    // --- Dot: views ---

    @Test
    fun testDotOfD3Slices() {
        val a = mk.ndarray(mk[mk[mk[1.0], mk[0.0]], mk[mk[2.0], mk[3.0]]])

        assertFloatingNDArray(mk.ndarray(mk[mk[1.0, 0.0], mk[0.0, 0.0]]), NativeLinAlg.dot(a[0], a[0].transpose()))
        assertFloatingNDArray(mk.ndarray(mk[mk[4.0, 6.0], mk[6.0, 9.0]]), NativeLinAlg.dot(a[1], a[1].transpose()))
    }

    @Test
    fun testDotOfTransposedMatrixAndVector() {
        val wide = mk.ndarray(mk[mk[1.0, 2.0, 3.0], mk[4.0, 5.0, 6.0]])
        val tall = mk.ndarray(mk[mk[1.0, 4.0], mk[2.0, 5.0], mk[3.0, 6.0]])

        assertFloatingNDArray(mk.ndarray(mk[41.0, 52.0, 63.0]), NativeLinAlg.dot(wide.transpose(), mk.ndarray(mk[1.0, 10.0])))
        assertFloatingNDArray(mk.ndarray(mk[321.0, 654.0]), NativeLinAlg.dot(tall.transpose(), mk.ndarray(mk[1.0, 10.0, 100.0])))
    }

    @Test
    fun testDotOfViewsFloat() {
        assertMatrixDotOfViews({ rows, cols -> data.getFloatM(rows, cols) }, { a, b -> NativeLinAlg.dot(a, b) }, 1e-4)
        assertMatrixVectorDotOfViews(
            { rows, cols -> data.getFloatM(rows, cols) }, data::getFloatV, { a, b -> NativeLinAlg.dot(a, b) }, 1e-4
        )
    }

    @Test
    fun testDotOfViewsDouble() {
        assertMatrixDotOfViews({ rows, cols -> data.getDoubleM(rows, cols) }, { a, b -> NativeLinAlg.dot(a, b) }, 1e-10)
        assertMatrixVectorDotOfViews(
            { rows, cols -> data.getDoubleM(rows, cols) }, data::getDoubleV, { a, b -> NativeLinAlg.dot(a, b) }, 1e-10
        )
    }

    @Test
    fun testDotOfViewsComplexFloat() {
        assertMatrixDotOfViews({ rows, cols -> data.getComplexFloatM(rows, cols) }, { a, b -> NativeLinAlg.dot(a, b) }, 1e-4)
        assertMatrixVectorDotOfViews(
            { rows, cols -> data.getComplexFloatM(rows, cols) }, data::getComplexFloatV, { a, b -> NativeLinAlg.dot(a, b) }, 1e-4
        )
    }

    @Test
    fun testDotOfViewsComplexDouble() {
        assertMatrixDotOfViews({ rows, cols -> data.getComplexDoubleM(rows, cols) }, { a, b -> NativeLinAlg.dot(a, b) }, 1e-10)
        assertMatrixVectorDotOfViews(
            { rows, cols -> data.getComplexDoubleM(rows, cols) }, data::getComplexDoubleV, { a, b -> NativeLinAlg.dot(a, b) }, 1e-10
        )
    }

    @Test
    fun testDotOfComplexVectorViews() {
        val f = data.getComplexFloatM(5, 5)
        assertFloatingComplexNumber(
            NativeLinAlg.dot(f[2].deepCopy(), f[0..4, 3].deepCopy()), NativeLinAlg.dot(f[2], f[0..4, 3]), 1e-5f
        )
        val d = data.getComplexDoubleM(5, 5)
        assertFloatingComplexNumber(NativeLinAlg.dot(d[2].deepCopy(), d[0..4, 3].deepCopy()), NativeLinAlg.dot(d[2], d[0..4, 3]))
    }

    /**
     * Views that BLAS reads in place, in place as transposed, or only from a copy.
     * Several have an axis of length 1, whose stride is smaller than BLAS accepts for that axis.
     */
    private fun <T> views(matrix: (rows: Int, cols: Int) -> D2Array<T>): Map<String, MultiArray<T, D2>> {
        val a = matrix(6, 8)
        val cube = matrix(12, 5).reshape(3, 4, 5)
        val columns = matrix(8, 1).reshape(2, 4, 1)
        return mapOf(
            "transposed" to a.transpose(),
            "block" to a[1..4, 2..6],
            "transposed block" to a[1..4, 2..6].transpose(),
            "stepped" to a[0..5..2, 0..7..3],
            "row" to a[2..2, 0..7],
            "transposed row" to a[2..2, 0..7].transpose(),
            "stepped row" to a[1..1, 0..7..2],
            "column" to a[0..5, 3..3],
            "transposed column" to a[0..5, 3..3].transpose(),
            "3D slice" to cube[1],
            "transposed 3D slice" to cube[1].transpose(),
            "3D slice with one column" to columns[1],
            "transposed 3D slice with one column" to columns[1].transpose(),
        )
    }

    /** Checks that a product with a view equals the product with its packed copy. */
    private fun <T> assertMatrixDotOfViews(
        matrix: (rows: Int, cols: Int) -> D2Array<T>,
        dot: (MultiArray<T, D2>, MultiArray<T, D2>) -> NDArray<T, D2>,
        epsilon: Double,
    ) {
        for ((name, view) in views(matrix)) {
            val (rows, cols) = view.shape
            val copy = view.deepCopy()
            val left = matrix(3, rows)
            val right = matrix(cols, 3)
            assertCloseTo(dot(copy, right), dot(view, right), epsilon, "$name dot matrix")
            assertCloseTo(dot(left, copy), dot(left, view), epsilon, "matrix dot $name")
            assertCloseTo(dot(copy, copy.transpose().deepCopy()), dot(view, view.transpose()), epsilon, "$name dot its transpose")
        }
    }

    private fun <T> assertMatrixVectorDotOfViews(
        matrix: (rows: Int, cols: Int) -> D2Array<T>,
        vector: (size: Int) -> D1Array<T>,
        dot: (MultiArray<T, D2>, MultiArray<T, D1>) -> NDArray<T, D1>,
        epsilon: Double,
    ) {
        for ((name, view) in views(matrix)) {
            val x = vector(view.shape[1])
            assertCloseTo(dot(view.deepCopy(), x), dot(view, x), epsilon, "$name dot vector")
        }
    }

    private fun <T, D : Dimension> assertCloseTo(
        expected: NDArray<T, D>, actual: NDArray<T, D>, epsilon: Double, message: String
    ) {
        assertContentEquals(expected.shape, actual.shape, message)
        val difference = expected.toList().zip(actual.toList()).maxOf { (e, a) -> distance(e, a) }
        assertTrue(difference <= epsilon, "$message: expected <$expected>, actual <$actual>")
    }

    private fun distance(a: Any?, b: Any?): Double = when {
        a is ComplexFloat && b is ComplexFloat -> (a - b).abs().toDouble()
        a is ComplexDouble && b is ComplexDouble -> (a - b).abs()
        a is Number && b is Number -> abs(a.toDouble() - b.toDouble())
        else -> error("Cannot compare $a and $b")
    }

    // --- Inverse ---

    @Test
    fun `compute inverse matrix of float`() {
        val a = data.getFloatM(117)
        val ainv = NativeLinAlg.inv(a)

        assertFloatingNDArray(mk.identity(117), NativeLinAlg.dot(a, ainv), 1e-4f)
    }

    @Test
    fun `compute inverse matrix of double`() {
        val a = data.getDoubleM(376)
        val ainv = NativeLinAlg.inv(a)

        assertFloatingNDArray(mk.identity(376), NativeLinAlg.dot(a, ainv))
    }

    @Test
    fun `compute inverse matrix of complex float`() {
        val a = data.getComplexFloatM(84)
        val ainv = NativeLinAlg.inv(a)

        assertComplexFloatingNDArray(mk.identity(84), NativeLinAlg.dot(a, ainv), 1e-4f)
    }

    @Test
    fun `compute inverse matrix of complex double`() {
        val a = data.getComplexDoubleM(83)
        val ainv = NativeLinAlg.inv(a)

        assertComplexFloatingNDArray(mk.identity(83), NativeLinAlg.dot(a, ainv))
    }

    // --- QR decomposition ---

    @Test
    fun testReducedQrDouble() {
        val random = Random(216)
        assertReducedQr({ m, n -> mk.d2array(m, n) { random.nextDouble() } }, 1e-10) { NativeLinAlgEx.qr(it) }
    }

    @Test
    fun testReducedQrFloat() {
        val random = Random(216)
        assertReducedQr({ m, n -> mk.d2array(m, n) { random.nextFloat() } }, 1e-4) { NativeLinAlgEx.qrF(it) }
    }

    @Test
    fun testReducedQrComplexFloat() {
        val random = Random(216)
        assertReducedQr(
            { m, n -> mk.d2array(m, n) { ComplexFloat(random.nextFloat(), random.nextFloat()) } }, 1e-4
        ) { NativeLinAlgEx.qrC(it) }
    }

    @Test
    fun testReducedQrComplexDouble() {
        val random = Random(216)
        assertReducedQr(
            { m, n -> mk.d2array(m, n) { ComplexDouble(random.nextDouble(), random.nextDouble()) } }, 1e-10
        ) { NativeLinAlgEx.qrC(it) }
    }

    @Test
    fun testQrOfEmptyMatrixReturnsEmptyFactors() {
        val numericTypes = listOf(
            DataType.ByteDataType, DataType.ShortDataType, DataType.IntDataType,
            DataType.LongDataType, DataType.FloatDataType, DataType.DoubleDataType
        )
        for ((m, n) in listOf(0 to 0, 3 to 0, 0 to 3)) {
            val expectedQ = intArrayOf(m, 0)
            val expectedR = intArrayOf(0, n)

            for (dtype in numericTypes) {
                val (q, r) = NativeLinAlgEx.qr(mk.zeros<Number, D2>(intArrayOf(m, n), dtype))
                assertContentEquals(expectedQ, q.shape, "qr $dtype ${m}x$n: shape of Q")
                assertContentEquals(expectedR, r.shape, "qr $dtype ${m}x$n: shape of R")
                assertEquals(DataType.DoubleDataType, q.dtype)
                assertEquals(DataType.DoubleDataType, r.dtype)
            }

            val (qf, rf) = NativeLinAlgEx.qrF(mk.zeros<Float>(m, n))
            assertContentEquals(expectedQ, qf.shape, "qrF ${m}x$n: shape of Q")
            assertContentEquals(expectedR, rf.shape, "qrF ${m}x$n: shape of R")
            assertEquals(DataType.FloatDataType, qf.dtype)
            assertEquals(DataType.FloatDataType, rf.dtype)

            val (qcf, rcf) = NativeLinAlgEx.qrC(mk.zeros<ComplexFloat>(m, n))
            assertContentEquals(expectedQ, qcf.shape, "qrC ComplexFloat ${m}x$n: shape of Q")
            assertContentEquals(expectedR, rcf.shape, "qrC ComplexFloat ${m}x$n: shape of R")
            assertEquals(DataType.ComplexFloatDataType, qcf.dtype)
            assertEquals(DataType.ComplexFloatDataType, rcf.dtype)

            val (qcd, rcd) = NativeLinAlgEx.qrC(mk.zeros<ComplexDouble>(m, n))
            assertContentEquals(expectedQ, qcd.shape, "qrC ComplexDouble ${m}x$n: shape of Q")
            assertContentEquals(expectedR, rcd.shape, "qrC ComplexDouble ${m}x$n: shape of R")
            assertEquals(DataType.ComplexDoubleDataType, qcd.dtype)
            assertEquals(DataType.ComplexDoubleDataType, rcd.dtype)
        }
    }

    // --- PLU decomposition ---

    @Test
    fun `plu decomposition D`() {
        val a = data.getDoubleM(5)
        val (p, l, u) = NativeLinAlgEx.plu(a)

        // Verify P * L * U = A
        val lu = NativeLinAlgEx.dotMM(l, u)
        val plu = NativeLinAlgEx.dotMM(p, lu)
        assertFloatingNDArray(a, plu, epsilon = 1e-8)
    }

    @Test
    fun `plu decomposition F`() {
        val a = data.getFloatM(5)
        val (p, l, u) = NativeLinAlgEx.pluF(a)

        val lu = NativeLinAlgEx.dotMM(l, u)
        val plu = NativeLinAlgEx.dotMM(p, lu)
        assertFloatingNDArray(a, plu, epsilon = 1e-5f)
    }

    @Test
    fun `plu decomposition ComplexDouble`() {
        val a = data.getComplexDoubleM(4)
        val (p, l, u) = NativeLinAlgEx.pluC(a)

        val lu = NativeLinAlgEx.dotMMComplex(l, u)
        val plu = NativeLinAlgEx.dotMMComplex(p, lu)
        assertComplexFloatingNDArray(a, plu, epsilon = 1e-8)
    }

    // --- SVD decomposition ---

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun `svd decomposition D`() {
        val a = data.getDoubleM(4, 3)
        val (u, s, vt) = NativeLinAlgEx.svd(a)

        // Reconstruct: A = U[:, :k] * diag(S) * Vt[:k, :]
        val k = s.size
        val sigma = mk.zeros<Double>(k, k)
        for (i in 0 until k) sigma[i, i] = s[i]

        val uTrunc = u[0 until u.shape[0], 0 until k].deepCopy()
        val vtTrunc = vt[0 until k, 0 until vt.shape[1]].deepCopy()
        val reconstructed = NativeLinAlgEx.dotMM(NativeLinAlgEx.dotMM(uTrunc, sigma), vtTrunc)
        assertFloatingNDArray(a, reconstructed, epsilon = 1e-8)
    }

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun `svd decomposition F`() {
        val a = data.getFloatM(3, 4)
        val (u, s, vt) = NativeLinAlgEx.svdF(a)

        val k = s.size
        val sigma = mk.zeros<Float>(k, k)
        for (i in 0 until k) sigma[i, i] = s[i]

        val uTrunc = u[0 until u.shape[0], 0 until k].deepCopy()
        val vtTrunc = vt[0 until k, 0 until vt.shape[1]].deepCopy()
        val reconstructed = NativeLinAlgEx.dotMM(NativeLinAlgEx.dotMM(uTrunc, sigma), vtTrunc)
        assertFloatingNDArray(a, reconstructed, epsilon = 1e-5f)
    }

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun testSvdOfComplexDoubleMatrix() {
        val a = data.getComplexDoubleM(4, 3)
        val (u, s, vt) = NativeLinAlgEx.svdC(a)

        val k = s.size
        val sigma = mk.zeros<ComplexDouble>(k, k)
        for (i in 0 until k) sigma[i, i] = s[i]

        val uTrunc = u[0 until u.shape[0], 0 until k].deepCopy()
        val vtTrunc = vt[0 until k, 0 until vt.shape[1]].deepCopy()
        val reconstructed = NativeLinAlgEx.dotMMComplex(NativeLinAlgEx.dotMMComplex(uTrunc, sigma), vtTrunc)
        assertComplexFloatingNDArray(a, reconstructed, epsilon = 1e-8)
    }

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun testSvdOfComplexFloatMatrix() {
        val a = data.getComplexFloatM(3, 4)
        val (u, s, vt) = NativeLinAlgEx.svdC(a)

        val k = s.size
        val sigma = mk.zeros<ComplexFloat>(k, k)
        for (i in 0 until k) sigma[i, i] = s[i]

        val uTrunc = u[0 until u.shape[0], 0 until k].deepCopy()
        val vtTrunc = vt[0 until k, 0 until vt.shape[1]].deepCopy()
        val reconstructed = NativeLinAlgEx.dotMMComplex(NativeLinAlgEx.dotMMComplex(uTrunc, sigma), vtTrunc)
        assertComplexFloatingNDArray(a, reconstructed, epsilon = 1e-5f)
    }

    @OptIn(ExperimentalMultikApi::class)
    @Test
    fun testSvdOfEmptyMatrixReturnsIdentityFactors() {
        val (u, s, vt) = NativeLinAlgEx.svd(mk.zeros<Double>(0, 3))
        assertContentEquals(intArrayOf(0, 0), u.shape)
        assertEquals(0, s.size)
        assertEquals(mk.identity<Double>(3), vt)

        val (u2, s2, vt2) = NativeLinAlgEx.svd(mk.zeros<Double>(3, 0))
        assertEquals(mk.identity<Double>(3), u2)
        assertEquals(0, s2.size)
        assertContentEquals(intArrayOf(0, 0), vt2.shape)
    }

    // --- Eigenvalues ---

    @Test
    fun `compute eigenvalues of diagonal matrix D`() {
        // Diagonal matrix has known eigenvalues equal to diagonal entries
        val a = mk.ndarray(
            mk[mk[3.0, 0.0, 0.0],
                mk[0.0, 1.0, 0.0],
                mk[0.0, 0.0, 2.0]]
        )
        val eigvals = NativeLinAlgEx.eigVals(a)

        // Sort eigenvalues by real part for deterministic comparison
        val sorted = (0 until eigvals.size).map { eigvals[it] }.sortedBy { it.re }
        assertFloatingComplexNumber(ComplexDouble(1.0, 0.0), sorted[0])
        assertFloatingComplexNumber(ComplexDouble(2.0, 0.0), sorted[1])
        assertFloatingComplexNumber(ComplexDouble(3.0, 0.0), sorted[2])
    }

    @Test
    fun `compute eigenvalues of diagonal matrix F`() {
        val a = mk.ndarray(
            mk[mk[3.0f, 0.0f],
                mk[0.0f, 5.0f]]
        )
        val eigvals = NativeLinAlgEx.eigValsF(a)

        val sorted = (0 until eigvals.size).map { eigvals[it] }.sortedBy { it.re.toDouble() }
        assertFloatingComplexNumber(ComplexFloat(3.0f, 0.0f), sorted[0], epsilon = 1e-5f)
        assertFloatingComplexNumber(ComplexFloat(5.0f, 0.0f), sorted[1], epsilon = 1e-5f)
    }

    private val realWithComplexPair = mk.ndarray(mk[mk[1.0, 2.0, 3.0], mk[-4.0, 5.0, 6.0], mk[7.0, -8.0, 9.0]])

    @Test
    fun testEigOfRealMatrixReturnsExactConjugatePairs() {
        val (w, v) = NativeLinAlgEx.eig(realWithComplexPair)

        assertEigenpairs(realWithComplexPair.toType(), w, v, epsilon = 1e-10)
        val (real, pair) = w.toList().partition { it.im == 0.0 }
        assertEquals(1, real.size)
        assertEquals(pair[0].re, pair[1].re)
        assertEquals(pair[0].im, -pair[1].im)
    }

    @Test
    fun testEigFOfRealMatrixReturnsExactConjugatePairs() {
        val a = realWithComplexPair.toType<Double, Float, D2>()
        val (w, v) = NativeLinAlgEx.eigF(a)

        assertEigenpairs(a.toType(), w, v, epsilon = 1e-4f)
        val (real, pair) = w.toList().partition { it.im == 0f }
        assertEquals(1, real.size)
        assertEquals(pair[0].re, pair[1].re)
        assertEquals(pair[0].im, -pair[1].im)
    }

    @Test
    fun testEigOfComplexDoubleMatrix() {
        val a = data.getComplexDoubleM(3)
        val (w, v) = NativeLinAlgEx.eigC(a)
        assertEigenpairs(a, w, v, epsilon = 1e-10)
    }

    @Test
    fun testEigOfComplexFloatMatrix() {
        val a = data.getComplexFloatM(3)
        val (w, v) = NativeLinAlgEx.eigC(a)
        assertEigenpairs(a, w, v, epsilon = 1e-5f)
    }

    @Test
    fun testEigValsOfComplexTriangularMatrix() {
        val d = mk.ndarray(
            mk[mk[ComplexDouble(1.0, 1.0), ComplexDouble(2.0, 0.0)],
                mk[ComplexDouble.zero, ComplexDouble(3.0, -2.0)]]
        )
        val dVals = NativeLinAlgEx.eigValsC(d).toList().sortedBy { it.re }
        assertFloatingComplexNumber(ComplexDouble(1.0, 1.0), dVals[0])
        assertFloatingComplexNumber(ComplexDouble(3.0, -2.0), dVals[1])

        val f = mk.ndarray(
            mk[mk[ComplexFloat(1f, 1f), ComplexFloat(2f, 0f)],
                mk[ComplexFloat.zero, ComplexFloat(3f, -2f)]]
        )
        val fVals = NativeLinAlgEx.eigValsC(f).toList().sortedBy { it.re }
        assertFloatingComplexNumber(ComplexFloat(1f, 1f), fVals[0], epsilon = 1e-5f)
        assertFloatingComplexNumber(ComplexFloat(3f, -2f), fVals[1], epsilon = 1e-5f)
    }

    @Test
    fun testEigOfEmptyMatrixReturnsEmptyResults() {
        val empty = mk.zeros<Double>(0, 0)
        val (w, v) = NativeLinAlgEx.eig(empty)
        assertEquals(0, w.size)
        assertContentEquals(intArrayOf(0, 0), v.shape)
        assertEquals(0, NativeLinAlgEx.eigVals(empty).size)
    }

    private fun assertEigenpairs(
        a: MultiArray<ComplexDouble, D2>, w: D1Array<ComplexDouble>, v: D2Array<ComplexDouble>, epsilon: Double
    ) {
        val av = NativeLinAlgEx.dotMMComplex(a, v)
        for (i in 0 until w.size) for (j in 0 until w.size) {
            assertFloatingComplexNumber(w[j] * v[i, j], av[i, j], epsilon)
        }
    }

    private fun assertEigenpairs(
        a: MultiArray<ComplexFloat, D2>, w: D1Array<ComplexFloat>, v: D2Array<ComplexFloat>, epsilon: Float
    ) {
        val av = NativeLinAlgEx.dotMMComplex(a, v)
        for (i in 0 until w.size) for (j in 0 until w.size) {
            assertFloatingComplexNumber(w[j] * v[i, j], av[i, j], epsilon)
        }
    }

    // --- Matrix pow ---

    @Test
    fun testMatrixPow() {
        val random = Random(42)
        val double = mk.d2array(5, 5) { random.nextInt(-1, 2).toDouble() }
        val float = double.toType<Float>()
        for (n in 0..9) {
            for (a in listOf(double, double.transpose(), double[1..4, 0..3])) {
                assertEquals(powByProducts(a, n), NativeLinAlg.pow(a, n))
            }
            for (a in listOf(float, float.transpose(), float[1..4, 0..3])) {
                assertEquals(powByProducts(a, n), NativeLinAlg.pow(a, n))
            }
        }
    }

    private fun <T : Number> powByProducts(a: MultiArray<T, D2>, n: Int): NDArray<T, D2> {
        var product = mk.identity<T>(a.shape[0], a.dtype)
        repeat(n) { product = NativeLinAlgEx.dotMM(product, a) }
        return product
    }

    // --- Norm ---

    @Test
    fun `compute norm`() {
        val a = mk.arange<Double>(9) - 4.0
        val b = a.reshape(3, 3)

        assertFloatingNumber(7.745966692414834, NativeLinAlgEx.norm(b, Norm.Fro))
        assertFloatingNumber(9.0, NativeLinAlgEx.norm(b, Norm.Inf))
        assertFloatingNumber(7.0, NativeLinAlgEx.norm(b, Norm.N1))
        assertFloatingNumber(4.0, NativeLinAlgEx.norm(b, Norm.Max))
    }

    @Test
    fun `compute norm F`() {
        val a = data.getFloatM(3)
        val aDouble = mk.d2array<Double>(3, 3) { a.data[it].toDouble() }

        // Float norm should be consistent with Double norm
        val normFro = NativeLinAlgEx.normF(a, Norm.Fro)
        val normFroD = NativeLinAlgEx.norm(aDouble, Norm.Fro)
        assertFloatingNumber(normFroD.toFloat(), normFro, epsilon = 1e-5f)

        val normInf = NativeLinAlgEx.normF(a, Norm.Inf)
        val normInfD = NativeLinAlgEx.norm(aDouble, Norm.Inf)
        assertFloatingNumber(normInfD.toFloat(), normInf, epsilon = 1e-5f)

        val normN1 = NativeLinAlgEx.normF(a, Norm.N1)
        val normN1D = NativeLinAlgEx.norm(aDouble, Norm.N1)
        assertFloatingNumber(normN1D.toFloat(), normN1, epsilon = 1e-5f)

        val normMax = NativeLinAlgEx.normF(a, Norm.Max)
        val normMaxD = NativeLinAlgEx.norm(aDouble, Norm.Max)
        assertFloatingNumber(normMaxD.toFloat(), normMax, epsilon = 1e-5f)
    }

    @Test
    fun testNormOfViews() {
        for ((name, view) in views { rows, cols -> data.getDoubleM(rows, cols) }) {
            for (norm in Norm.entries) {
                assertEquals(NativeLinAlgEx.norm(view.deepCopy(), norm), NativeLinAlgEx.norm(view, norm), 1e-12, "$norm of $name")
            }
        }
        for ((name, view) in views { rows, cols -> data.getFloatM(rows, cols) }) {
            for (norm in Norm.entries) {
                assertEquals(NativeLinAlgEx.normF(view.deepCopy(), norm), NativeLinAlgEx.normF(view, norm), 1e-5f, "$norm of $name")
            }
        }
    }

    @Test
    fun `compute norm for vector`() {
        val vector = mk.ndarray(mk[1.1, 0.0, 3.2, 2.3, 5.0])

        // Vector norm goes through LinAlg extension function
        assertEquals(6.460650122085238, mk.linalg.norm(vector, Norm.Fro))
        assertEquals(11.600000000000001, mk.linalg.norm(vector, Norm.Inf))
        assertEquals(5.0, mk.linalg.norm(vector, Norm.N1))
        assertEquals(5.0, mk.linalg.norm(vector, Norm.Max))
    }
}
