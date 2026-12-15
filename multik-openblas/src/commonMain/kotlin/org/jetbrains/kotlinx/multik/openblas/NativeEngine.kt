package org.jetbrains.kotlinx.multik.openblas

import org.jetbrains.kotlinx.multik.api.Engine
import org.jetbrains.kotlinx.multik.api.EngineMultikException
import org.jetbrains.kotlinx.multik.api.EngineType
import org.jetbrains.kotlinx.multik.api.NativeEngineType
import org.jetbrains.kotlinx.multik.api.linalg.LinAlg
import org.jetbrains.kotlinx.multik.api.math.Math
import org.jetbrains.kotlinx.multik.api.stat.Statistics
import org.jetbrains.kotlinx.multik.openblas.linalg.JniLinAlg
import org.jetbrains.kotlinx.multik.openblas.linalg.NativeLinAlg
import org.jetbrains.kotlinx.multik.openblas.math.NativeMath
import org.jetbrains.kotlinx.multik.openblas.stat.NativeStatistics


public open class NativeEngine : Engine() {

    override val name: String
        get() = type.name

    override val type: EngineType
        get() = NativeEngineType

    override fun getMath(): Math {
        return NativeMath
    }

    override fun getLinAlg(): LinAlg {
        return NativeLinAlg
    }

    override fun getStatistics(): Statistics {
        return NativeStatistics
    }

    public companion object {
        /**
         * Sets the number of threads OpenBLAS uses for one linear algebra call, for every [NativeEngine] in
         * the process.
         *
         * It waits for running `inv`, `solve` and `plu` calls on large matrices to finish, and calls that start
         * after it returns use the new number. If the application already calls the engine from several threads
         * at once, 1 is usually faster: each call then runs on its calling thread, without waiting for the others.
         *
         * On the JVM, each class loader that loads Multik has its own copy of the native library, with its own
         * number.
         *
         * ```
         * NativeEngine.setNumThreads(1)
         * ```
         *
         * @param n the number of threads. OpenBLAS uses at most 64, so a larger [n] sets 64.
         * @throws IllegalArgumentException if [n] is less than 1.
         * @throws EngineMultikException if the native library can't be loaded.
         * @see getNumThreads
         */
        public fun setNumThreads(n: Int) {
            require(n >= 1) { "The number of threads must be positive, but was $n." }
            ensureNativeLibraryLoaded()
            JniLinAlg.setNumThreads(n)
        }

        /**
         * Returns the number of threads OpenBLAS uses for one linear algebra call.
         *
         * Until [setNumThreads] is called, it is taken from the first of the environment variables
         * `OPENBLAS_NUM_THREADS`, `GOTO_NUM_THREADS` and `OMP_NUM_THREADS` that is set to a positive number, or
         * else is the number of CPUs. This initial number never exceeds the number of CPUs or 64.
         *
         * @throws EngineMultikException if the native library can't be loaded.
         * @see setNumThreads
         */
        public fun getNumThreads(): Int {
            ensureNativeLibraryLoaded()
            return JniLinAlg.getNumThreads()
        }
    }
}
