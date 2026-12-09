package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.api.d1array
import org.jetbrains.kotlinx.multik.api.d2array
import org.jetbrains.kotlinx.multik.api.d3array
import org.jetbrains.kotlinx.multik.api.d4array
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.zeros
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertIs

class ViewTest {

    @Test
    fun testMutableViewOfDNArrayAlongSeveralAxesHasDNDimension() {
        val a = mk.zeros<Int>(2, 2, 2, 2, 2, 2)
        val view = a.mutableView(intArrayOf(1, 0), intArrayOf(0, 1))
        assertEquals(4, assertIs<DN>(view.dim).d)
    }

    @Test
    fun testRoundTripThroughAsDNArrayRestoresTheDimension() {
        assertIs<D1>(mk.d1array(2) { it }.asDNArray().asD1Array().dim)
        assertIs<D2>(mk.d2array(2, 3) { it }.asDNArray().asD2Array().dim)
        assertIs<D3>(mk.d3array(2, 3, 1) { it }.asDNArray().asD3Array().dim)
        assertIs<D4>(mk.d4array(2, 3, 1, 2) { it }.asDNArray().asD4Array().dim)
    }

    @Test
    fun testWritableViewWithMarkerResultTypeTakesTheDimensionOfItsRank() {
        val a = mk.zeros<Int>(2, 2, 2)
        assertIs<D2>(a.writableView<Int, D3, Dim2>(0, 0).dim)
        assertIs<D2>(a.writableView<Int, D3, Dim2>(intArrayOf(0), intArrayOf(0)).dim)
    }
}
