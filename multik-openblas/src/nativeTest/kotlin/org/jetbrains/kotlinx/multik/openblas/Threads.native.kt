package org.jetbrains.kotlinx.multik.openblas

import kotlin.native.concurrent.ObsoleteWorkersApi
import kotlin.native.concurrent.TransferMode
import kotlin.native.concurrent.Worker

actual fun runOnSmallStack(block: () -> Unit) {
    runConcurrently(1) { block() }
}

@OptIn(ObsoleteWorkersApi::class)
actual fun runConcurrently(threads: Int, block: (index: Int) -> Unit) {
    val workers = List(threads) { Worker.start() }
    try {
        val futures = workers.mapIndexed { i, worker ->
            worker.execute(TransferMode.SAFE, { { block(i) } }) { job -> runCatching(job).exceptionOrNull() }
        }
        futures.map { it.result }.firstOrNull { it != null }?.let { throw it }
    } finally {
        workers.forEach { it.requestTermination().result }
    }
}
