package org.jetbrains.kotlinx.multik.openblas

/**
 * Runs [block] on another thread and rethrows what it throws.
 * The thread has a 512 KiB stack on the JVM; on Native it is a Worker, whose stack is 512 KiB on macOS.
 */
expect fun runOnSmallStack(block: () -> Unit)

/** Runs [block] on [threads] such threads at once and rethrows the first failure. */
expect fun runConcurrently(threads: Int, block: (index: Int) -> Unit)
