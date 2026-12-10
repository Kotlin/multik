package org.jetbrains.kotlinx.multik.ndarray.data

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import org.jetbrains.kotlinx.multik.ndarray.operations.CopyStrategy
import kotlin.test.Test
import kotlin.test.assertEquals

class ToTypeTest {

    @Test
    fun testToTypeWithOneTypeArgument() {
        val row = mk.ndarray(mk[mk[1, 2, 3], mk[4, 5, 6]])[1] as D1Array<Int>
        val longs = row.toType<Long>(CopyStrategy.MEANINGFUL)

        assertEquals(mk.ndarray(mk[4L, 5L, 6L]), longs)
        assertEquals(3, longs.data.size)
    }
}
