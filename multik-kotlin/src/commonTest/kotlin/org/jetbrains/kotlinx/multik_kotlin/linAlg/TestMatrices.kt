package org.jetbrains.kotlinx.multik_kotlin.linAlg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.get
import kotlin.math.hypot
import kotlin.random.Random

/**
 * A matrix as rows of complex numbers, whatever its element type and layout. The tests do their own arithmetic on
 * it, so a check of one engine function does not depend on another one.
 */
internal typealias Rows = List<List<ComplexDouble>>

internal fun MultiArray<*, D2>.rows(): Rows = List(shape[0]) { i -> List(shape[1]) { j -> complex(this[i, j]) } }

/** This vector as a matrix of one row. */
internal fun MultiArray<*, D1>.row(): Rows = listOf(List(size) { complex(this[it]) })

/** This vector as a matrix of one column. */
internal fun MultiArray<*, D1>.column(): Rows = List(size) { listOf(complex(this[it])) }

internal fun complex(x: Any?): ComplexDouble = when (x) {
    is ComplexDouble -> x
    is ComplexFloat -> ComplexDouble(x.re.toDouble(), x.im.toDouble())
    is Number -> ComplexDouble(x.toDouble(), 0.0)
    else -> error("Unexpected element $x")
}

internal operator fun Rows.times(other: Rows): Rows = List(size) { i ->
    List(other[0].size) { j -> other.indices.fold(ComplexDouble.zero) { sum, l -> sum + this[i][l] * other[l][j] } }
}

internal operator fun Rows.div(scale: Double): Rows = map { row -> row.map { it / scale } }

internal fun Rows.conjugateTranspose(): Rows = List(this[0].size) { j -> List(size) { i -> this[i][j].conjugate() } }

internal fun identityRows(n: Int): Rows =
    List(n) { i -> List(n) { j -> if (i == j) ComplexDouble.one else ComplexDouble.zero } }

internal fun maxDifference(a: Rows, b: Rows): Double =
    a.indices.maxOf { i -> a[i].indices.maxOf { j -> hypot(a[i][j].re - b[i][j].re, a[i][j].im - b[i][j].im) } }

/** A [rows]×[cols] matrix of [dtype]; a real type takes the real parts of the values. */
internal fun <T> matrixOf(dtype: DataType, rows: Int, cols: Int, value: (i: Int, j: Int) -> ComplexDouble): D2Array<T> {
    val result = mk.zeros<T, D2>(intArrayOf(rows, cols), dtype)
    for (i in 0 until rows) for (j in 0 until cols) result.data[i * cols + j] = element(dtype, value(i, j))
    return result
}

/** A vector of [dtype]; a real type takes the real parts of the values. */
internal fun <T> vectorOf(dtype: DataType, size: Int, value: (i: Int) -> ComplexDouble): D1Array<T> {
    val result = mk.zeros<T, D1>(intArrayOf(size), dtype)
    for (i in 0 until size) result.data[i] = element(dtype, value(i))
    return result
}

/** A matrix with the real and the imaginary parts of the elements in [-1, 1). */
internal fun <T> randomMatrix(dtype: DataType, rows: Int, cols: Int, random: Random): D2Array<T> =
    matrixOf(dtype, rows, cols) { _, _ -> ComplexDouble(random.nextDouble(-1.0, 1.0), random.nextDouble(-1.0, 1.0)) }

@Suppress("UNCHECKED_CAST")
private fun <T> element(dtype: DataType, value: ComplexDouble): T = when (dtype) {
    DataType.ByteDataType -> value.re.toInt().toByte()
    DataType.ShortDataType -> value.re.toInt().toShort()
    DataType.IntDataType -> value.re.toInt()
    DataType.LongDataType -> value.re.toLong()
    DataType.FloatDataType -> value.re.toFloat()
    DataType.DoubleDataType -> value.re
    DataType.ComplexFloatDataType -> ComplexFloat(value.re.toFloat(), value.im.toFloat())
    DataType.ComplexDoubleDataType -> value
} as T
