package org.jetbrains.kotlinx.multik.openblas

import kotlin.native.concurrent.ObsoleteWorkersApi
import kotlin.native.concurrent.TransferMode
import kotlin.native.concurrent.Worker
import kotlin.native.concurrent.waitForMultipleFutures
import kotlin.test.fail
import kotlin.time.Duration.Companion.minutes
import kotlin.time.TimeSource

actual fun runOnSmallStack(block: () -> Unit) {
    runConcurrently(1) { block() }
}

@OptIn(ObsoleteWorkersApi::class)
actual fun runConcurrently(threads: Int, block: (index: Int) -> Unit) {
    val workers = List(threads) { Worker.start() }
    val futures = workers.mapIndexed { i, worker ->
        worker.execute(TransferMode.SAFE, { { block(i) } }) { job -> runCatching(job).exceptionOrNull() }
    }
    val deadline = TimeSource.Monotonic.markNow() + 2.minutes
    var pending = futures
    while (pending.isNotEmpty() && deadline.hasNotPassedNow()) {
        val left = (-deadline.elapsedNow()).inWholeMilliseconds.toInt()
        pending = pending - waitForMultipleFutures(pending, left.coerceAtLeast(1))
    }
    if (pending.isNotEmpty()) fail("$threads threads did not finish in 2 minutes")
    workers.forEach { it.requestTermination().result }
    futures.map { it.result }.firstOrNull { it != null }?.let { throw it }
}
