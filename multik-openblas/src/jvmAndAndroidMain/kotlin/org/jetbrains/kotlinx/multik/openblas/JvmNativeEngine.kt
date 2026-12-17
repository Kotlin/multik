package org.jetbrains.kotlinx.multik.openblas

import org.jetbrains.kotlinx.multik.api.EngineMultikException
import org.jetbrains.kotlinx.multik.api.linalg.LinAlg
import org.jetbrains.kotlinx.multik.api.math.Math
import org.jetbrains.kotlinx.multik.api.stat.Statistics
import org.jetbrains.kotlinx.multik.openblas.linalg.NativeLinAlg
import org.jetbrains.kotlinx.multik.openblas.math.NativeMath
import org.jetbrains.kotlinx.multik.openblas.stat.NativeStatistics

public class JvmNativeEngine: NativeEngine() {
    override fun getMath(): Math {
        ensureNativeLibraryLoaded()
        return NativeMath
    }

    override fun getLinAlg(): LinAlg {
        ensureNativeLibraryLoaded()
        return NativeLinAlg
    }

    override fun getStatistics(): Statistics {
        ensureNativeLibraryLoaded()
        return NativeStatistics
    }
}

private val multikJni: Loader by lazy { libLoader("multik_jni") }

internal actual fun ensureNativeLibraryLoaded() {
    if (!multikJni.isLoaded && !multikJni.load()) {
        throw EngineMultikException(
            "Failed to load the multik_jni native library on " +
                "${System.getProperty("os.name")} ${System.getProperty("os.arch")}."
        )
    }
}
