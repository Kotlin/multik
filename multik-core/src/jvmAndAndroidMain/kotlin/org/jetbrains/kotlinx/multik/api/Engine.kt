package org.jetbrains.kotlinx.multik.api

import java.util.*
import java.util.concurrent.ConcurrentHashMap

/**
 * Finds engines with [ServiceLoader], first through the class loader of [Engine], then, if it finds none,
 * through the context class loader of the current thread.
 *
 * @throws IllegalStateException if no engine is found.
 */
public actual fun enginesProvider(): Map<EngineType, Engine> {
    val engineList = loadEngines(Engine::class.java.classLoader)
        .ifEmpty { loadEngines(Thread.currentThread().contextClassLoader) }

    if (engineList.isEmpty()) {
        error(
            """Fail to find engine. Consider to add one of the following dependencies: 
 - multik-default
 - multik-kotlin
 - multik-openblas"""
        )
    }

    return ConcurrentHashMap(engineList.associateBy { it.type })
}

private fun loadEngines(loader: ClassLoader?): List<Engine> =
    ServiceLoader.load(Engine::class.java, loader).toList()
