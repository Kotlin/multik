package org.jetbrains.kotlinx.multik.openblas.linalg

import org.jetbrains.kotlinx.multik.api.identity
import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.openblas.DataStructure
import org.jetbrains.kotlinx.multik.openblas.NativeEngine
import org.jetbrains.kotlinx.multik.openblas.NativeTestBase
import org.jetbrains.kotlinx.multik.openblas.assertComplexFloatingNDArray
import org.jetbrains.kotlinx.multik.openblas.assertFloatingNDArray
import org.jetbrains.kotlinx.multik.openblas.runConcurrently
import org.jetbrains.kotlinx.multik.openblas.runOnSmallStack
import kotlin.concurrent.atomics.AtomicBoolean
import kotlin.concurrent.atomics.AtomicInt
import kotlin.concurrent.atomics.AtomicLong
import kotlin.concurrent.atomics.ExperimentalAtomicApi
import kotlin.concurrent.atomics.incrementAndFetch
import kotlin.test.Test
import kotlin.test.assertTrue
import kotlin.time.Duration
import kotlin.time.Duration.Companion.microseconds
import kotlin.time.Duration.Companion.milliseconds
import kotlin.time.TimeSource

private const val N = 300

class NativeLinAlgThreadsTest : NativeTestBase() {

    @Test
    fun testInvOnSmallStack() = runOnSmallStack {
        val f = data.getFloatM(N)
        assertFloatingNDArray(mk.identity<Float>(N), NativeLinAlgEx.dotMM(f, NativeLinAlgEx.invF(f)), 1e-2f)
        val d = data.getDoubleM(N)
        assertFloatingNDArray(mk.identity<Double>(N), NativeLinAlgEx.dotMM(d, NativeLinAlgEx.inv(d)), 1e-8)
        val cf = data.getComplexFloatM(N)
        assertComplexFloatingNDArray(
            mk.identity<ComplexFloat>(N), NativeLinAlgEx.dotMMComplex(cf, NativeLinAlgEx.invC(cf)), 1e-2f
        )
        val cd = data.getComplexDoubleM(N)
        assertComplexFloatingNDArray(
            mk.identity<ComplexDouble>(N), NativeLinAlgEx.dotMMComplex(cd, NativeLinAlgEx.invC(cd)), 1e-8
        )
    }

    @Test
    fun testSolveOnSmallStack() = runOnSmallStack {
        val (fa, fb) = data.getFloatMV(N)
        assertFloatingNDArray(fb, NativeLinAlgEx.dotMV(fa, NativeLinAlgEx.solveF(fa, fb)), 1e-2f)
        val (da, db) = data.getDoubleMV(N)
        assertFloatingNDArray(db, NativeLinAlgEx.dotMV(da, NativeLinAlgEx.solve(da, db)), 1e-8)
        val (cfa, cfb) = data.getComplexFloatMV(N)
        assertComplexFloatingNDArray(cfb, NativeLinAlgEx.dotMVComplex(cfa, NativeLinAlgEx.solveC(cfa, cfb)), 1e-2f)
        val (cda, cdb) = data.getComplexDoubleMV(N)
        assertComplexFloatingNDArray(cdb, NativeLinAlgEx.dotMVComplex(cda, NativeLinAlgEx.solveC(cda, cdb)), 1e-8)
    }

    @Test
    fun testPluOnSmallStack() = runOnSmallStack {
        val f = data.getFloatM(N)
        val (fp, fl, fu) = NativeLinAlgEx.pluF(f)
        assertFloatingNDArray(f, NativeLinAlgEx.dotMM(fp, NativeLinAlgEx.dotMM(fl, fu)), 1e-3f)
        val d = data.getDoubleM(N)
        val (dp, dl, du) = NativeLinAlgEx.plu(d)
        assertFloatingNDArray(d, NativeLinAlgEx.dotMM(dp, NativeLinAlgEx.dotMM(dl, du)), 1e-10)
        val cf = data.getComplexFloatM(N)
        val (cfp, cfl, cfu) = NativeLinAlgEx.pluC(cf)
        assertComplexFloatingNDArray(
            cf, NativeLinAlgEx.dotMMComplex(cfp, NativeLinAlgEx.dotMMComplex(cfl, cfu)), 1e-3f
        )
        val cd = data.getComplexDoubleM(N)
        val (cdp, cdl, cdu) = NativeLinAlgEx.pluC(cd)
        assertComplexFloatingNDArray(
            cd, NativeLinAlgEx.dotMMComplex(cdp, NativeLinAlgEx.dotMMComplex(cdl, cdu)), 1e-10
        )
    }

    @Test
    fun testConcurrentLuOps() = runConcurrently(4) { i -> checkLuOps(DataStructure(i)) }

    @OptIn(ExperimentalAtomicApi::class)
    @Test
    fun testSetNumThreadsWaitsForRunningLuCalls() {
        val initial = NativeEngine.getNumThreads()
        NativeEngine.setNumThreads(1)
        try {
            val n = 2000
            val a = DoubleArray(n * n) { if (it % (n + 1) == 0) n.toDouble() else it % 1000 / 1000.0 }
            val start = TimeSource.Monotonic.markNow()
            val started = AtomicBoolean(false)
            val invReturned = AtomicLong(0)
            val setCalled = AtomicLong(0)
            val setReturned = AtomicLong(0)
            runConcurrently(2) { i ->
                if (i == 0) {
                    started.store(true)
                    JniLinAlg.inv(n, a, n)
                    invReturned.store(start.elapsedNow().inWholeMicroseconds)
                } else {
                    while (!started.load()) {}
                    spin(100.milliseconds)
                    setCalled.store(start.elapsedNow().inWholeMicroseconds)
                    NativeEngine.setNumThreads(2)
                    setReturned.store(start.elapsedNow().inWholeMicroseconds)
                }
            }
            assertTrue(invReturned.load() > setCalled.load(), "inv finished before setNumThreads was called")
            val early = (invReturned.load() - setReturned.load()).microseconds
            assertTrue(early < 50.milliseconds, "setNumThreads returned $early before inv")
        } finally {
            NativeEngine.setNumThreads(initial)
        }
    }

    @OptIn(ExperimentalAtomicApi::class)
    @Test
    fun testSetNumThreadsDuringConcurrentLuOps() {
        val initial = NativeEngine.getNumThreads()
        val finishedWorkers = AtomicInt(0)
        try {
            runConcurrently(4) { i ->
                if (i == 0) {
                    var threads = 1
                    while (finishedWorkers.load() < 3) {
                        NativeEngine.setNumThreads(threads)
                        threads = 3 - threads
                        spin(2.milliseconds)
                    }
                } else {
                    try {
                        checkLuOps(DataStructure(i))
                    } finally {
                        finishedWorkers.incrementAndFetch()
                    }
                }
            }
        } finally {
            NativeEngine.setNumThreads(initial)
        }
    }

    private fun checkLuOps(data: DataStructure) {
        repeat(3) {
            val a = data.getDoubleM(N)
            assertFloatingNDArray(mk.identity<Double>(N), NativeLinAlgEx.dotMM(a, NativeLinAlgEx.inv(a)), 1e-8)
            val (sa, sb) = data.getDoubleMV(N)
            assertFloatingNDArray(sb, NativeLinAlgEx.dotMV(sa, NativeLinAlgEx.solve(sa, sb)), 1e-8)
            val (p, l, u) = NativeLinAlgEx.plu(a)
            assertFloatingNDArray(a, NativeLinAlgEx.dotMM(p, NativeLinAlgEx.dotMM(l, u)), 1e-10)
        }
    }

    private fun spin(duration: Duration) {
        val start = TimeSource.Monotonic.markNow()
        while (start.elapsedNow() < duration) {}
    }
}
