package org.jetbrains.kotlinx.multik.openblas

import org.jetbrains.kotlinx.multik.api.EngineMultikException

internal expect fun libLoader(name: String): Loader

/**
 * Loads the native library once per class loader, where the platform needs loading.
 *
 * @throws EngineMultikException if the library can't be loaded.
 */
internal expect fun ensureNativeLibraryLoaded()

internal interface Loader {
    val isLoaded: Boolean

    fun load(): Boolean

    fun manualLoad(javaPath: String? = null): Boolean
}
