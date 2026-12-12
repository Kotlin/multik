package org.jetbrains.kotlinx.multik.openblas

import java.util.concurrent.CyclicBarrier
import java.util.concurrent.TimeUnit
import kotlin.test.fail

actual fun runOnSmallStack(block: () -> Unit) {
    runConcurrently(1) { block() }
}

actual fun runConcurrently(threads: Int, block: (index: Int) -> Unit) {
    val barrier = CyclicBarrier(threads)
    val errors = arrayOfNulls<Throwable>(threads)
    val workers = List(threads) { i ->
        Thread(null, {
            try {
                barrier.await()
                block(i)
            } catch (e: Throwable) {
                errors[i] = e
            }
        }, "linalg-$i", 512L * 1024)
    }
    workers.forEach { it.start() }
    val deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(2)
    workers.forEach { it.join(maxOf(1L, TimeUnit.NANOSECONDS.toMillis(deadline - System.nanoTime()))) }
    if (workers.any { it.isAlive }) fail("$threads threads did not finish in 2 minutes")
    errors.firstOrNull { it != null }?.let { throw it }
}
