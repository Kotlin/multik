package org.jetbrains.kotlinx.multik.openblas

internal actual fun libLoader(name: String): Loader = AndroidLoader(name)

/**
 * Loads the JNI library that the AAR ships in `jni/<abi>/`, under the same name for every ABI.
 * Android installs the library for the app's ABI with the app, so it is only loaded by name:
 * [manualLoad] ignores `javaPath`.
 */
internal class AndroidLoader(private val name: String) : Loader {
    override val isLoaded: Boolean
        get() = _isLoaded

    @Volatile
    private var _isLoaded: Boolean = false

    private val lock = Any()

    override fun load(): Boolean {
        synchronized(lock) {
            if (_isLoaded) return true

            return try {
                System.loadLibrary(name)
                _isLoaded = true
                true
            } catch (e: SecurityException) {
                println("No access to the library file: ${e.message}")
                false
            } catch (e: Throwable) {
                println("Unknown error: ${e.message}")
                false
            }
        }
    }

    override fun manualLoad(javaPath: String?): Boolean = load()
}
