package org.jetbrains.kotlinx.multik.default.linalg

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarray
import kotlin.test.Test
import kotlin.test.assertEquals

class DefaultLinAlgTest {

    @Test
    fun testPowOfAnIntMatrix() {
        val a = mk.ndarray(mk[mk[1, 1], mk[1, 0]])
        assertEquals(mk.ndarray(mk[mk[3, 2], mk[2, 1]]), DefaultLinAlg.pow(a, 3))
    }
}
