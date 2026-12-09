package org.jetbrains.kotlinx.multik_kotlin

import org.jetbrains.kotlinx.multik.api.KEEngineType
import org.jetbrains.kotlinx.multik.api.enginesProvider
import kotlin.test.Test
import kotlin.test.assertTrue

class EngineDiscoveryTest {

    @Test
    fun testEnginesProviderWhenContextClassLoaderCannotSeeEngines() {
        val thread = Thread.currentThread()
        val original = thread.contextClassLoader
        thread.contextClassLoader = object : ClassLoader(null) {}
        try {
            val engines = enginesProvider()
            assertTrue(KEEngineType in engines, "KEEngine not found, engines: ${engines.keys.map { it.name }}")
        } finally {
            thread.contextClassLoader = original
        }
    }
}
