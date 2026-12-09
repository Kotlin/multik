package org.jetbrains.kotlinx.multik.ndarray.data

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
}
