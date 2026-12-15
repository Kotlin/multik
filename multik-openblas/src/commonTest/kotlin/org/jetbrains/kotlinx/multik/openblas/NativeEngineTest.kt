package org.jetbrains.kotlinx.multik.openblas

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class NativeEngineTest : NativeTestBase() {

    @Test
    fun testSetNumThreads() {
        val initial = NativeEngine.getNumThreads()
        try {
            NativeEngine.setNumThreads(1)
            assertEquals(1, NativeEngine.getNumThreads())
            NativeEngine.setNumThreads(2)
            assertEquals(2, NativeEngine.getNumThreads())
        } finally {
            NativeEngine.setNumThreads(initial)
        }
    }

    @Test
    fun testSetNumThreadsRejectsNonPositive() {
        assertFailsWith<IllegalArgumentException> { NativeEngine.setNumThreads(0) }
    }
}
