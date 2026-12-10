package org.jetbrains.kotlinx.multik.ndarray.operation

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.operations.abs
import org.jetbrains.kotlinx.multik.ndarray.operations.inplace
import org.jetbrains.kotlinx.multik.ndarray.operations.math
import kotlin.test.Test
import kotlin.test.assertEquals

class InplaceTest {

    @Test
    fun testAbsOfNegativeFloatingPointElements() {
        val a = mk.ndarray(mk[-1.5, 2.5])
        a.inplace { math { abs() } }
        assertEquals(mk.ndarray(mk[1.5, 2.5]), a)

        val b = mk.ndarray(mk[-3.0e9f, -1.5f])
        b.inplace { math { abs() } }
        assertEquals(mk.ndarray(mk[3.0e9f, 1.5f]), b)
    }
}
