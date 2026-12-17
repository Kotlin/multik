package org.jetbrains.kotlinx.multik.ndarray.operations

import org.jetbrains.kotlinx.multik.api.mk
import org.jetbrains.kotlinx.multik.api.ndarrayCommon
import org.jetbrains.kotlinx.multik.api.toCommonNDArray
import org.jetbrains.kotlinx.multik.api.zeros
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDouble
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexDoubleArray
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloat
import org.jetbrains.kotlinx.multik.ndarray.complex.ComplexFloatArray
import org.jetbrains.kotlinx.multik.ndarray.complex.copyInto
import org.jetbrains.kotlinx.multik.ndarray.complex.union
import org.jetbrains.kotlinx.multik.ndarray.data.D1
import org.jetbrains.kotlinx.multik.ndarray.data.D1Array
import org.jetbrains.kotlinx.multik.ndarray.data.D2
import org.jetbrains.kotlinx.multik.ndarray.data.D2Array
import org.jetbrains.kotlinx.multik.ndarray.data.D3
import org.jetbrains.kotlinx.multik.ndarray.data.D4
import org.jetbrains.kotlinx.multik.ndarray.data.DataType
import org.jetbrains.kotlinx.multik.ndarray.data.Dimension
import org.jetbrains.kotlinx.multik.ndarray.data.MultiArray
import org.jetbrains.kotlinx.multik.ndarray.data.NDArray
import org.jetbrains.kotlinx.multik.ndarray.data.asDNArray
import org.jetbrains.kotlinx.multik.ndarray.data.compareTo
import org.jetbrains.kotlinx.multik.ndarray.data.computeStrides
import org.jetbrains.kotlinx.multik.ndarray.data.get
import org.jetbrains.kotlinx.multik.ndarray.data.initMemoryView
import org.jetbrains.kotlinx.multik.ndarray.data.requireEqualShape
import kotlin.experimental.ExperimentalTypeInference
import kotlin.experimental.and
import kotlin.experimental.or
import kotlin.jvm.JvmName
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Returns `true` if this array is a transposed view of contiguous data.
 *
 * A transposed array has zero offset, spans the full backing data, and has strides
 * that correspond to the reverse of a contiguous row-major layout.
 * Always returns `false` for 1-dimensional arrays.
 */
public fun <T, D : Dimension> MultiArray<T, D>.isTransposed(): Boolean {
    val x = this as NDArray<T, D>
    if (x.dim == D1) return false
    return x.offset == 0 && x.size == x.data.size
            && x.strides.reversedArray().contentEquals(computeStrides(x.shape.reversedArray()))
}

/**
 * Performs element-wise logical AND, returning an [Int] array of 0s and 1s.
 *
 * For integer types, this is a bitwise AND. For floating-point types, each element is
 * truthy unless it is zero or NaN — the result is `1` when both elements are truthy, `0` otherwise.
 *
 * Both arrays must have the same shape.
 *
 * @param other the right-hand operand (not modified).
 * @return a new [NDArray] of [Int] with `1` where both elements are truthy, `0` otherwise.
 * @throws IllegalArgumentException if the shapes differ.
 * @see [or]
 */
// TODO: boolean array
public infix fun <T : Number, D : Dimension> MultiArray<T, D>.and(other: MultiArray<T, D>): NDArray<Int, D> {
    requireEqualShape(this.shape, other.shape)

    val ret = mk.zeros<Int, D>(this.shape, DataType.IntDataType)
    val lIter = this.iterator()
    val rIter = other.iterator()
    for (i in ret.data.indices) {
        ret.data[i] = when (dtype) {
            DataType.DoubleDataType -> {
                val l = lIter.next().toDouble()
                val r = rIter.next().toDouble()
                when {
                    l == 0.0 || r == 0.0 -> 0
                    l.isNaN() || r.isNaN() -> 0
                    else -> 1
                }
            }
            DataType.FloatDataType -> {
                val l = lIter.next().toFloat()
                val r = rIter.next().toFloat()
                when {
                    l == 0f || r == 0f -> 0
                    l.isNaN() || r.isNaN() -> 0
                    else -> 1
                }
            }
            DataType.IntDataType -> lIter.next().toInt() and rIter.next().toInt()
            DataType.LongDataType -> (lIter.next().toLong() and rIter.next().toLong()).toInt()
            DataType.ShortDataType -> (lIter.next().toShort() and rIter.next().toShort()).toInt()
            DataType.ByteDataType -> (lIter.next().toByte() and rIter.next().toByte()).toInt()
            else -> throw UnsupportedOperationException("`and` is not supported for ${dtype.name}.")
        }
    }
    return ret
}

/**
 * Performs element-wise logical OR, returning an [Int] array of 0s and 1s.
 *
 * For integer types, this is a bitwise OR. For floating-point types, each element is
 * truthy unless it is zero or NaN — the result is `0` only when both elements are falsy.
 *
 * Both arrays must have the same shape.
 *
 * @param other the right-hand operand (not modified).
 * @return a new [NDArray] of [Int] with `1` where at least one element is truthy, `0` otherwise.
 * @throws IllegalArgumentException if the shapes differ.
 * @see [and]
 */
public infix fun <T : Number, D : Dimension> MultiArray<T, D>.or(other: MultiArray<T, D>): NDArray<Int, D> {
    requireEqualShape(this.shape, other.shape)

    val ret = mk.zeros<Int, D>(this.shape, DataType.IntDataType)
    val lIter = this.iterator()
    val rIter = other.iterator()
    for (i in ret.data.indices) {
        ret.data[i] = when (dtype) {
            DataType.DoubleDataType -> {
                val l = lIter.next().toDouble()
                val r = rIter.next().toDouble()
                when {
                    l == 0.0 && r == 0.0 -> 0
                    l.isNaN() && r.isNaN() -> 0
                    else -> 1
                }
            }
            DataType.FloatDataType -> {
                val l = lIter.next().toFloat()
                val r = rIter.next().toFloat()
                when {
                    l == 0f && r == 0f -> 0
                    l.isNaN() && r.isNaN() -> 0
                    else -> 1
                }
            }
            DataType.IntDataType -> lIter.next().toInt() or rIter.next().toInt()
            DataType.LongDataType -> (lIter.next().toLong() or rIter.next().toLong()).toInt()
            DataType.ShortDataType -> (lIter.next().toShort() or rIter.next().toShort()).toInt()
            DataType.ByteDataType -> (lIter.next().toByte() or rIter.next().toByte()).toInt()
            else -> throw UnsupportedOperationException("`or` is not supported for ${dtype.name}.")
        }
    }
    return ret
}


/**
 * Returns `true` if all elements match the given [predicate].
 * If an ndarray is empty, then always returns `true`.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.all(predicate: (T) -> Boolean): Boolean {
    if (isEmpty()) return true
    for (element in this) if (!predicate(element)) return false
    return true
}

/**
 * Returns `true` if collection has at least one element.
 * @see NDArray.isNotEmpty
 */
public fun <T, D : Dimension> MultiArray<T, D>.any(): Boolean {
    return isNotEmpty()
}

/**
 * Returns `true` if at least one element matches the given [predicate].
 * If an ndarray is empty, then always returns `false`.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.any(predicate: (T) -> Boolean): Boolean {
    if (isEmpty()) return false
    for (element in this) if (predicate(element)) return true
    return false
}

/**
 * Creates a [Sequence] instance that wraps the original collection returning its elements when being iterated.
 */
public fun <T, D : Dimension> MultiArray<T, D>.asSequence(): Sequence<T> {
    return Sequence { this.iterator() }
}

/**
 * Returns a [Map] containing key-value pairs provided by [transform] function
 * applied to elements of the given collection.
 *
 * If any of two pairs would have the same key the last one gets added to the map.
 *
 * The returned map preserves the entry iteration order of the original collection.
 */
public inline fun <T, D : Dimension, K, V> MultiArray<T, D>.associate(transform: (T) -> Pair<K, V>): Map<K, V> {
    val capacity = mapCapacity(this.size).coerceAtLeast(16)
    return associateTo(LinkedHashMap(capacity), transform)
}

/**
 * Returns a [Map] containing the elements from the given collection indexed by the key
 * returned from [keySelector] function applied to each element.
 *
 * If any two elements would have the same key returned by [keySelector] the last one gets added to the map.
 *
 * The returned map preserves the entry iteration order of the original collection.
 */
public inline fun <T, D : Dimension, K> MultiArray<T, D>.associateBy(keySelector: (T) -> K): Map<K, T> {
    val capacity = mapCapacity(size).coerceAtLeast(16)
    return associateByTo(LinkedHashMap(capacity), keySelector)
}

/**
 * Returns a [Map] containing the values provided by [valueTransform] and indexed by [keySelector] functions applied to elements of the given collection.
 *
 * If any two elements would have the same key returned by [keySelector] the last one gets added to the map.
 *
 * The returned map preserves the entry iteration order of the original collection.
 */
public inline fun <T, D : Dimension, K, V> MultiArray<T, D>.associateBy(
    keySelector: (T) -> K, valueTransform: (T) -> V
): Map<K, V> {
    val capacity = mapCapacity(size).coerceAtLeast(16)
    return associateByTo(LinkedHashMap(capacity), keySelector, valueTransform)
}

/**
 * Populates and returns the [destination] mutable map with key-value pairs,
 * where key is provided by the [keySelector] function applied to each element of the given collection
 * and value is the element itself.
 *
 * If any two elements would have the same key returned by [keySelector] the last one gets added to the map.
 */
public inline fun <T, D : Dimension, K, M : MutableMap<in K, in T>> MultiArray<T, D>.associateByTo(
    destination: M, keySelector: (T) -> K
): M {
    for (element in this)
        destination.put(keySelector(element), element)
    return destination
}

/**
 * Populates and returns the [destination] mutable map with key-value pairs,
 * where key is provided by the [keySelector] function and
 * and value is provided by the [valueTransform] function applied to elements of the given collection.
 *
 * If any two elements would have the same key returned by [keySelector] the last one gets added to the map.
 */
public inline fun <T, D : Dimension, K, V, M : MutableMap<in K, in V>> MultiArray<T, D>.associateByTo(
    destination: M, keySelector: (T) -> K, valueTransform: (T) -> V
): M {
    for (element in this)
        destination.put(keySelector(element), valueTransform(element))
    return destination
}

/**
 * Populates and returns the [destination] mutable map with key-value pairs
 * provided by [transform] function applied to each element of the given collection.
 *
 * If any of two pairs would have the same key the last one gets added to the map.
 */
public inline fun <T, D : Dimension, K, V, M : MutableMap<in K, in V>> MultiArray<T, D>.associateTo(
    destination: M, transform: (T) -> Pair<K, V>
): M {
    for (element in this)
        destination += transform(element)
    return destination
}

/**
 * Returns a [Map] where keys are elements from the given collection and values are
 * produced by the [valueSelector] function applied to each element.
 *
 * If any two elements are equal, the last one gets added to the map.
 *
 * The returned map preserves the entry iteration order of the original collection.
 */
public inline fun <K, D : Dimension, V> MultiArray<K, D>.associateWith(valueSelector: (K) -> V): Map<K, V> {
    val capacity = mapCapacity(size).coerceAtLeast(16)
    return associateWithTo(LinkedHashMap(capacity), valueSelector)
}

/**
 * Populates and returns the [destination] mutable map with key-value pairs for each element of the given collection,
 * where key is the element itself and value is provided by the [valueSelector] function applied to that key.
 *
 * If any two elements are equal, the last one overwrites the former value in the map.
 */
public inline fun <K, D : Dimension, V, M : MutableMap<in K, in V>> MultiArray<K, D>.associateWithTo(
    destination: M, valueSelector: (K) -> V
): M {
    for (element in this)
        destination.put(element, valueSelector(element))
    return destination
}

/**
 * Returns an average value of elements in the ndarray.
 */
// TODO: complex number
public fun <T : Number, D : Dimension> MultiArray<T, D>.average(): Double {
    var sum = 0.0
    var count = 0
    for (element in this) {
        sum += element.toDouble()
        if (++count < 0) throw ArithmeticException("Count overflow has happened.")
    }
    return if (count == 0) Double.NaN else sum / count
}

/**
 * Splits this ndarray into a 2-D ndarray.
 * The last elements in the resulting ndarray may be zero.
 *
 * @param size number of elements in axis 1.
 */
public fun <T, D : Dimension> MultiArray<T, D>.chunked(size: Int): NDArray<T, D2> {
    return windowed(size, size, limit = false)
}

/**
 * Returns `true` if [element] is found in the collection.
 */
public operator fun <T, D : Dimension> MultiArray<T, D>.contains(element: T): Boolean {
    return indexOf(element) >= 0
}

/**
 * Returns the number of elements in an ndarray.
 */
@Suppress("NOTHING_TO_INLINE")
public inline fun <T, D : Dimension> MultiArray<T, D>.count(): Int = size

/**
 * Returns the number of elements matching the given [predicate].
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.count(predicate: (T) -> Boolean): Int {
    if (isEmpty()) return 0
    var count = 0
    for (element in this) if (predicate(element)) if (++count < 0) throw ArithmeticException("Count overflow has happened.")
    return count
}

/**
 * Returns a new array containing only distinct elements from the given array.
 */
public fun <T, D : Dimension> MultiArray<T, D>.distinct(): NDArray<T, D1> = this.toMutableSet().toCommonNDArray(this.dtype)

/**
 * Returns a new array containing only elements from the given array
 * having distinct keys returned by the given [selector] function.
 */
public inline fun <T, D : Dimension, K> MultiArray<T, D>.distinctBy(selector: (T) -> K): NDArray<T, D1> {
    val set = HashSet<K>()
    val list = ArrayList<T>()
    for (e in this) {
        val key = selector(e)
        if (set.add(key))
            list.add(e)
    }
    return list.toCommonNDArray(this.dtype)
}

/**
 * Drops first n elements.
 */
public fun <T> MultiArray<T, D1>.drop(n: Int): D1Array<T> {
    if (n == 0) return D1Array(this.data.copyOf(), shape = shape.copyOf(), dim = D1)
    val resultSize = size - abs(n)
    if (resultSize < 0) return D1Array(initMemoryView(0, dtype), shape = intArrayOf(0), dim = D1)
    val k = if (n < 0) 0 else n
    val d = initMemoryView(resultSize, dtype) { this[it + k] }
    val shape = intArrayOf(resultSize)
    return D1Array(d, shape = shape, dim = D1)
}

/**
 * Drops elements that don't satisfy the [predicate].
 */
public inline fun <T> MultiArray<T, D1>.dropWhile(predicate: (T) -> Boolean): NDArray<T, D1> {
    var yielding = false
    val list = ArrayList<T>()
    for (item in this)
        if (yielding)
            list.add(item)
        else if (!predicate(item)) {
            list.add(item)
            yielding = true
        }
    return list.toCommonNDArray(this.dtype)
}

/**
 * Return a new array contains elements matching filter.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.filter(predicate: (T) -> Boolean): D1Array<T> {
    val list = ArrayList<T>()
    forEach { if (predicate(it)) list.add(it) }
    return list.toCommonNDArray(this.dtype)
}

/**
 * Return a new array contains elements matching filter.
 */
@JvmName("filterD1Indexed")
public inline fun <T> MultiArray<T, D1>.filterIndexed(predicate: (index: Int, T) -> Boolean): D1Array<T> {
    val list = ArrayList<T>()
    forEachIndexed { index, element -> if (predicate(index, element)) list.add(element) }
    return list.toCommonNDArray(this.dtype)
}


/**
 * Return a new array contains elements matching filter.
 */
@JvmName("filterDNIndexed")
public inline fun <T, D : Dimension> MultiArray<T, D>.filterMultiIndexed(predicate: (index: IntArray, T) -> Boolean): D1Array<T> {
    val list = ArrayList<T>()
    forEachMultiIndexed { index, element -> if (predicate(index, element)) list.add(element) }
    return list.toCommonNDArray(this.dtype)
}

/**
 * Return a new array contains elements matching filter.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.filterNot(predicate: (T) -> Boolean): D1Array<T> {
    val list = ArrayList<T>()
    for (element in this) if (!predicate(element)) list.add(element)
    return list.toCommonNDArray(this.dtype)
}

/**
 * Returns the first element matching the given [predicate], or `null` if no such element was found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.find(predicate: (T) -> Boolean): T? {
    return firstOrNull(predicate)
}

/**
 * Returns the last element matching the given [predicate], or `null` if no such element was found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.findLast(predicate: (T) -> Boolean): T? {
    return lastOrNull(predicate)
}

/**
 * Returns first element.
 * @throws [NoSuchElementException] if the collection is empty.
 */
public fun <T, D : Dimension> MultiArray<T, D>.first(): T {
    if (isEmpty()) throw NoSuchElementException("NDArray is empty.")
    return this.data[this.offset]
}

/**
 * Returns the first element matching the given [predicate].
 * @throws [NoSuchElementException] if no such element is found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.first(predicate: (T) -> Boolean): T {
    for (element in this) if (predicate(element)) return element
    throw NoSuchElementException("NDArray contains no element matching the predicate.")
}

/**
 * Returns the first element, or `null` if the collection is empty.
 */
public fun <T, D : Dimension> MultiArray<T, D>.firstOrNull(): T? {
    return if (isEmpty()) null else return this.first()
}

/**
 * Returns the first element matching the given [predicate], or `null` if element was not found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.firstOrNull(predicate: (T) -> Boolean): T? {
    for (element in this) if (predicate(element)) return element
    return null
}

/**
 * Returns a flat ndarray of all elements resulting from calling the [transform] function on each element
 * in this ndarray.
 */
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.flatMap(transform: (T) -> Iterable<R>): D1Array<R> {
    val destination = ArrayList<R>()
    for (element in this) {
        val list = transform(element)
        destination.addAll(list)
    }
    return destination.toCommonNDArray(inferDataType(destination))
}

/**
 * Returns a flat ndarray of all elements resulting from calling the [transform] function on each element and its single
 * index in this d1 ndarray.
 */
@JvmName("flatMapD1Indexed")
public inline fun <T, reified R : Any> MultiArray<T, D1>.flatMapIndexed(transform: (index: Int, T) -> Iterable<R>): D1Array<R> {
    var index = 0
    val destination = ArrayList<R>()
    for (element in this) {
        val list = transform(checkIndexOverflow(index++), element)
        destination.addAll(list)
    }
    return destination.toCommonNDArray(inferDataType(destination))
}

/**
 * Returns a flat ndarray of all elements resulting from calling the [transform] function on each element and its multi
 * index in this dn ndarray.
 */
@JvmName("flatMapDNIndexed")
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.flatMapMultiIndexed(transform: (index: IntArray, T) -> Iterable<R>): D1Array<R> {
    val indexIter = this.multiIndices.iterator()
    val destination = ArrayList<R>()
    for (element in this) {
        if (indexIter.hasNext()) {
            val list = transform(indexIter.next(), element)
            destination.addAll(list)
        } else {
            throw ArithmeticException("Index overflow has happened.")
        }
    }
    return destination.toCommonNDArray(inferDataType(destination))
}


/**
 * Accumulates value starting with [initial] value and applying [operation] from left to right to current accumulator value and each element.
 */
public inline fun <T, D : Dimension, R> MultiArray<T, D>.fold(initial: R, operation: (acc: R, T) -> R): R {
    var accumulator = initial
    for (element in this) accumulator = operation(accumulator, element)
    return accumulator
}

/**
 * Accumulates value starting with [initial] value and applying [operation] from left to right
 * to current accumulator value and each element with its index in the original ndarray.
 * @param [operation] function that takes the index of an element, current accumulator value
 * and the element itself, and calculates the next accumulator value.
 */
@JvmName("foldD1Indexed")
public inline fun <T, R> MultiArray<T, D1>.foldIndexed(
    initial: R, operation: (index: Int, acc: R, T) -> R
): R {
    var index = 0
    var accumulator = initial
    for (element in this) accumulator = operation(checkIndexOverflow(index++), accumulator, element)
    return accumulator
}

/**
 * Accumulates value starting with [initial] value and applying [operation] from left to right
 * to current accumulator value and each element with its index in the original ndarray.
 * @param [operation] function that takes the index of an element, current accumulator value
 * and the element itself, and calculates the next accumulator value.
 */
@JvmName("foldDNIndexed")
public inline fun <T, D : Dimension, R> MultiArray<T, D>.foldMultiIndexed(
    initial: R, operation: (index: IntArray, acc: R, T) -> R
): R {
    val indexIter = this.multiIndices.iterator()
    var accumulator = initial
    for (element in this) {
        if (indexIter.hasNext())
            accumulator = operation(indexIter.next(), accumulator, element)
        else
            throw ArithmeticException("Index overflow has happened.")
    }
    return accumulator
}

/**
 * Performs the given [action] on each element.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.forEach(action: (T) -> Unit) {
    for (element in this) action(element)
}

/**
 * Performs the given [action] on each element, providing sequential index with the element.
 * @param [action] function that takes the index of an element and the element itself
 * and performs the desired action on the element.
 */
@JvmName("forEachD1Indexed")
public inline fun <T> MultiArray<T, D1>.forEachIndexed(action: (index: Int, T) -> Unit) {
    var index = 0
    for (item in this) action(checkIndexOverflow(index++), item)
}

/**
 * Performs the given [action] on each element, providing sequential index with the element.
 * @param [action] function that takes the index of an element and the element itself
 * and performs the desired action on the element.
 */
@JvmName("forEachDNIndexed")
public inline fun <T, D : Dimension> MultiArray<T, D>.forEachMultiIndexed(action: (index: IntArray, T) -> Unit) {
    val indexIter = this.multiIndices.iterator()
    for (item in this) {
        if (indexIter.hasNext())
            action(indexIter.next(), item)
        else
            throw ArithmeticException("Index overflow has happened.")
    }
}


/**
 * Groups elements of a given ndarray by the key returned by [keySelector] for each element,
 * and returns a map where each group key is associated with an ndarray of matching elements.
 */
public inline fun <T, D : Dimension, K> MultiArray<T, D>.groupNDArrayBy(keySelector: (T) -> K): Map<K, NDArray<T, D1>> {
    return groupNDArrayByTo(LinkedHashMap(), keySelector)
}

/**
 * Groups values returned by [valueTransform] applied to each element of the given ndarray
 * with the key returned by [keySelector] applied to each element,
 * and returns a map where each group key is associated with an ndarray of matching values.
 */
// TODO: complex number
public inline fun <T, D : Dimension, K, reified V : Number> MultiArray<T, D>.groupNDArrayBy(
    keySelector: (T) -> K, valueTransform: (T) -> V
): Map<K, NDArray<V, D1>> {
    return groupNDArrayByTo(LinkedHashMap(), keySelector, valueTransform)
}

/**
 * Groups elements of the given array by the key returned by [keySelector] function applied to each
 * element and puts to the [destination] map each group key associated with an ndarray of corresponding elements.
 */
public inline fun <T, D : Dimension, K, M : MutableMap<in K, NDArray<T, D1>>> MultiArray<T, D>.groupNDArrayByTo(
    destination: M, keySelector: (T) -> K
): M {
    val map = LinkedHashMap<K, MutableList<T>>()
    for (element in this) {
        val key = keySelector(element)
        val list = map.getOrPut(key) { ArrayList() }
        list.add(element)
    }
    for (item in map) {
        destination.put(item.key, item.value.toCommonNDArray(dtype = this.dtype))
    }
    return destination
}

/**
 * Groups values returned by the [valueTransform] function applied to each element of the given ndarray by the key
 * returned by [keySelector] function applied to the element and puts to the destination map each group key
 * associated with an ndarray of corresponding values.
 */
public inline fun <T, D : Dimension, K, reified V : Any, M : MutableMap<in K, NDArray<V, D1>>> MultiArray<T, D>.groupNDArrayByTo(
    destination: M, keySelector: (T) -> K, valueTransform: (T) -> V
): M {
    val map = LinkedHashMap<K, MutableList<V>>()
    for (element in this) {
        val key = keySelector(element)
        val list = map.getOrPut(key) { ArrayList() }
        list.add(valueTransform(element))
    }
    for (item in map) {
        destination.put(item.key, item.value.toCommonNDArray(dtype = inferDataType(item.value)))
    }
    return destination
}

/**
 * Creates a [Grouping] source from an ndarray to be used later with one of group-and-fold operations using the
 * specified [keySelector] function to extract a key from each element.
 */
public inline fun <T, D : Dimension, K> MultiArray<T, D>.groupingNDArrayBy(crossinline keySelector: (T) -> K): Grouping<T, K> {
    return object : Grouping<T, K> {
        override fun sourceIterator(): Iterator<T> = this@groupingNDArrayBy.iterator()
        override fun keyOf(element: T): K = keySelector(element)
    }
}

/**
 * Returns first index of [element], or -1 if the collection does not contain element.
 */
public fun <T, D : Dimension> MultiArray<T, D>.indexOf(element: T): Int {
    var index = 0
    for (item in this) {
        checkIndexOverflow(index)
        if (element == item)
            return index
        index++
    }
    return -1
}

/**
 * Returns index of the first element matching the given [predicate], or -1 if the collection does not contain such element.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.indexOfFirst(predicate: (T) -> Boolean): Int {
    var index = 0
    for (item in this) {
        checkIndexOverflow(index)
        if (predicate(item))
            return index
        index++
    }
    return -1
}

/**
 * Returns index of the last element matching the given [predicate], or -1 if the collection does not contain such element.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.indexOfLast(predicate: (T) -> Boolean): Int {
    var lastIndex = -1
    var index = 0
    for (item in this) {
        checkIndexOverflow(index)
        if (predicate(item))
            lastIndex = index
        index++
    }
    return lastIndex
}

/**
 * Returns a set containing all elements that are contained by both this collection and the specified collection.
 *
 * The returned set preserves the element iteration order of the original collection.
 *
 * To get a set containing all elements that are contained at least in one of these collections use [union].
 */
public infix fun <T, D : Dimension> MultiArray<T, D>.intersect(other: Iterable<T>): Set<T> {
    val set = this.toMutableSet()
    set.retainAll(other)
    return set
}

/**
 * Appends the string from all the elements separated using [separator] and using the given [prefix] and [postfix] if supplied.
 *
 * If the collection could be huge, you can specify a non-negative value of [limit], in which case only the first [limit]
 * elements will be appended, followed by the [truncated] string (which defaults to "...").
 */
public fun <T, D : Dimension, A : Appendable> MultiArray<T, D>.joinTo(
    buffer: A, separator: CharSequence = ", ", prefix: CharSequence = "", postfix: CharSequence = "",
    limit: Int = -1, truncated: CharSequence = "...", transform: ((T) -> CharSequence)? = null
): A {
    buffer.append(prefix)
    var count = 0
    for (element in this) {
        if (++count > 1) buffer.append(separator)
        if (limit < 0 || count <= limit) {
            when {
                transform != null -> buffer.append(transform(element))
                element is CharSequence -> buffer.append(element)
                else -> buffer.append(element.toString())
            }
        } else break
    }
    if (limit in 0 until count) buffer.append(truncated)
    buffer.append(postfix)
    return buffer
}

/**
 * Creates a string from all the elements separated using [separator] and using the given [prefix] and [postfix] if supplied.
 *
 * If the collection could be huge, you can specify a non-negative value of [limit], in which case only the first [limit]
 * elements will be appended, followed by the [truncated] string (which defaults to "...").
 */
public fun <T, D : Dimension> MultiArray<T, D>.joinToString(
    separator: CharSequence = ", ", prefix: CharSequence = "", postfix: CharSequence = "",
    limit: Int = -1, truncated: CharSequence = "...", transform: ((T) -> CharSequence)? = null
): String {
    return joinTo(StringBuilder(), separator, prefix, postfix, limit, truncated, transform).toString()
}


/**
 * Returns the last element.
 * @throws [NoSuchElementException] if the collection is empty.
 */
public fun <T, D : Dimension> MultiArray<T, D>.last(): T {
    if (isEmpty()) throw NoSuchElementException("NDArray is empty.")
    val index = IntArray(dim.d) { shape[it] - 1 }
    return this.asDNArray()[index]
}


/**
 * Returns the last element matching the given [predicate].
 * @throws [NoSuchElementException] if no such element is found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.last(predicate: (T) -> Boolean): T {
    val ndarray = this.asDNArray()
    for (i in this.multiIndices.reverse) {
        val element = ndarray[i]
        if (predicate(element)) return element
    }
    throw NoSuchElementException("NDArray contains no element matching the predicate.")
}

/**
 * Returns last index of [element], or -1 if the collection does not contain element.
 */
public fun <T, D : Dimension> MultiArray<T, D>.lastIndexOf(element: T): Int {
    var lastIndex = -1
    var index = 0
    for (item in this) {
        if (index < 0) throw ArithmeticException("Index overflow has happened.")
        if (element == item)
            lastIndex = index
        index++
    }
    return lastIndex
}

/**
 * Returns the last element, or `null` if the list is empty.
 */
public fun <T, D : Dimension> MultiArray<T, D>.lastOrNull(): T? {
    return if (isEmpty()) null else this.asDNArray()[this.multiIndices.last]
}

/**
 * Returns the last element matching the given [predicate], or `null` if no such element was found.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.lastOrNull(predicate: (T) -> Boolean): T? {
    var last: T? = null
    for (element in this) {
        if (predicate(element)) {
            last = element
        }
    }
    return last
}


/**
 * Return a new array contains elements after applying [transform].
 */
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.map(transform: (T) -> R): NDArray<R, D> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    var count = 0
    for (el in this)
        data[count++] = transform(el)
    return NDArray(data, shape = shape, dim = dim)
}


/**
 * Returns the element-wise minimum of array elements for [this] and [other].
 */
@Suppress("unchecked_cast")
public fun <T: Number, D : Dimension> MultiArray<T, D>.minimum(other: MultiArray<T, D>): NDArray<T, D> {
    requireEqualShape(this.shape, other.shape)
    val ret = (this as NDArray).deepCopy()
    when (dtype) {
        DataType.DoubleDataType -> (ret as NDArray<Double, D>).commonAssignOp(other.iterator() as Iterator<Double>) { a, b -> min(a, b) }
        DataType.FloatDataType -> (ret as NDArray<Float, D>).commonAssignOp(other.iterator() as Iterator<Float>) { a, b -> min(a, b) }
        DataType.IntDataType -> (ret as NDArray<Int, D>).commonAssignOp(other.iterator() as Iterator<Int>) { a, b -> min(a, b) }
        DataType.LongDataType -> (ret as NDArray<Long, D>).commonAssignOp(other.iterator() as Iterator<Long>) { a, b -> min(a, b) }
        DataType.ShortDataType -> (ret as NDArray<Short, D>).commonAssignOp(other.iterator() as Iterator<Short>) { a, b -> (minOf(a, b)) }
        DataType.ByteDataType -> (ret as NDArray<Byte, D>).commonAssignOp(other.iterator() as Iterator<Byte>) { a, b -> (minOf(a, b)) }
        else -> throw UnsupportedOperationException("`minimum` is not supported for ${dtype.name}.")
    }
    return ret
}

/**
 * Returns the element-wise maximum of array elements for [this] and [other].
 */
public fun <T: Number, D : Dimension> MultiArray<T, D>.maximum(other: MultiArray<T, D>): NDArray<T, D> {
    requireEqualShape(this.shape, other.shape)
    val ret = (this as NDArray).deepCopy()
    when (dtype) {
        DataType.DoubleDataType -> (ret as NDArray<Double, D>).commonAssignOp(other.iterator() as Iterator<Double>) { a, b -> max(a, b) }
        DataType.FloatDataType -> (ret as NDArray<Float, D>).commonAssignOp(other.iterator() as Iterator<Float>) { a, b -> max(a, b) }
        DataType.IntDataType -> (ret as NDArray<Int, D>).commonAssignOp(other.iterator() as Iterator<Int>) { a, b -> max(a, b) }
        DataType.LongDataType -> (ret as NDArray<Long, D>).commonAssignOp(other.iterator() as Iterator<Long>) { a, b -> max(a, b) }
        DataType.ShortDataType -> (ret as NDArray<Short, D>).commonAssignOp(other.iterator() as Iterator<Short>) { a, b ->(maxOf (a, b)) }
        DataType.ByteDataType -> (ret as NDArray<Byte, D>).commonAssignOp(other.iterator() as Iterator<Byte>) { a, b ->(maxOf (a, b)) }
        else -> throw UnsupportedOperationException("`maximum` is not supported for ${dtype.name}.")
    }
    return ret
}

/**
 * Return a new array contains elements after applying [transform].
 */
@JvmName("mapD1Indexed")
public inline fun <T, reified R : Any> MultiArray<T, D1>.mapIndexed(transform: (index: Int, T) -> R): D1Array<R> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    var index = 0
    for (item in this)
        data[index] = transform(index++, item)
    return D1Array(data, shape = shape, dim = D1)
}

/**
 * Return a new array contains elements after applying [transform].
 */
@JvmName("mapDNIndexed")
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.mapMultiIndexed(transform: (index: IntArray, T) -> R): NDArray<R, D> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    val indexIter = this.multiIndices.iterator()
    var index = 0
    for (item in this) {
        if (indexIter.hasNext()) {
            data[index++] = transform(indexIter.next(), item)
        } else {
            throw ArithmeticException("Index overflow has happened.")
        }
    }
    return NDArray(data, shape = shape, dim = dim)
}

/**
 * Returns a new 1D array with only the non-null results of applying [transform] to each element and its index.
 *
 * ```
 * val a = mk.ndarray(mk[10, 20, 30, 40])
 * a.mapIndexedNotNull { i, v -> if (i % 2 == 0) v + i else null } // [10, 32]
 * ```
 *
 * @param transform maps an index and an element to a value of a supported element type [R], or to `null` to drop it.
 * @return a new [D1Array] of the non-null results in index order; empty if there are none.
 * @see [mapIndexed]
 */
@JvmName("mapD1IndexedNotNull")
public inline fun <T, reified R : Any> MultiArray<T, D1>.mapIndexedNotNull(transform: (index: Int, T) -> R?): D1Array<R> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    var count = 0
    forEachIndexed { index, element -> transform(index, element)?.let { data[count++] = it } }
    val result = if (count == size) data else data.copyInto(initMemoryView(count, newDtype), endIndex = count)
    return D1Array(result, shape = intArrayOf(count), dim = D1)
}

/**
 * Returns a new 1D array with only the non-null results of applying [transform] to each element and its
 * multi-dimensional index.
 *
 * Elements are visited in row-major order, and the result is 1D whatever the dimension of this array.
 *
 * ```
 * val a = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
 * a.mapMultiIndexedNotNull { idx, v -> if (idx[0] == idx[1]) v else null } // [1, 4]
 * ```
 *
 * @param transform maps a multi-dimensional index and an element to a value of a supported element type [R],
 * or to `null` to drop it.
 * @return a new [D1Array] of the non-null results; empty if there are none.
 * @see [mapMultiIndexed]
 */
@JvmName("mapDNIndexedNotNull")
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.mapMultiIndexedNotNull(transform: (index: IntArray, T) -> R?): D1Array<R> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    var count = 0
    forEachMultiIndexed { index, element -> transform(index, element)?.let { data[count++] = it } }
    val result = if (count == size) data else data.copyInto(initMemoryView(count, newDtype), endIndex = count)
    return D1Array(result, shape = intArrayOf(count), dim = D1)
}

/**
 * Returns a new 1D array with only the non-null results of applying [transform] to each element.
 *
 * Elements are visited in row-major order, and the result is 1D whatever the dimension of this array,
 * as with [filter].
 *
 * ```
 * val a = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
 * a.mapNotNull { if (it % 2 == 0) it * 10 else null } // [20, 40]
 * ```
 *
 * @param transform maps an element to a value of a supported element type [R], or to `null` to drop it.
 * @return a new [D1Array] of the non-null results; empty if there are none.
 * @see [map]
 * @see [filter]
 */
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.mapNotNull(transform: (T) -> R?): D1Array<R> {
    val newDtype = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(size, newDtype)
    var count = 0
    forEach { element -> transform(element)?.let { data[count++] = it } }
    val result = if (count == size) data else data.copyInto(initMemoryView(count, newDtype), endIndex = count)
    return D1Array(result, shape = intArrayOf(count), dim = D1)
}

/**
 * Returns the largest element or `null` if there are no elements.
 */
public fun <T : Number, D : Dimension> MultiArray<T, D>.max(): T? {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var max = iterator.next()
    while (iterator.hasNext()) {
        val e = iterator.next()
        if (max < e) max = e
    }
    return max
}

/**
 * Returns the first element yielding the largest value of the given function or `null` if there are no elements.
 */
public inline fun <T, D : Dimension, R : Comparable<R>> MultiArray<T, D>.maxBy(selector: (T) -> R): T? {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var maxElem = iterator.next()
    if (!iterator.hasNext()) return maxElem
    var maxValue = selector(maxElem)
    do {
        val e = iterator.next()
        val v = selector(e)
        if (maxValue < v) {
            maxElem = e
            maxValue = v
        }
    } while (iterator.hasNext())
    return maxElem
}

/**
 * Returns the first element having the largest value according to the provided [comparator] or `null` if there are no elements.
 */
public fun <T, D : Dimension> MultiArray<T, D>.maxWith(comparator: Comparator<in T>): T? {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var max = iterator.next()
    while (iterator.hasNext()) {
        val e = iterator.next()
        if (comparator.compare(max, e) < 0) max = e
    }
    return max
}

/**
 * Returns the smallest element or `null` if there are no elements.
 */
public fun <T, D : Dimension> MultiArray<T, D>.min(): T? where T : Number, T : Comparable<T> {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var min = iterator.next()
    while (iterator.hasNext()) {
        val e = iterator.next()
        if (min > e) min = e
    }
    return min
}

/**
 * Returns the first element yielding the smallest value of the given function or `null` if there are no elements.
 */
public inline fun <T, D : Dimension, R : Comparable<R>> MultiArray<T, D>.minBy(selector: (T) -> R): T? {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var minElem = iterator.next()
    if (!iterator.hasNext()) return minElem
    var minValue = selector(minElem)
    do {
        val e = iterator.next()
        val v = selector(e)
        if (minValue > v) {
            minElem = e
            minValue = v
        }
    } while (iterator.hasNext())
    return minElem
}

/**
 * Returns the first element having the smallest value according to the provided [comparator] or `null` if there are no elements.
 */
public fun <T, D : Dimension> MultiArray<T, D>.minWith(comparator: Comparator<in T>): T? {
    val iterator = iterator()
    if (!iterator.hasNext()) return null
    var min = iterator.next()
    while (iterator.hasNext()) {
        val e = iterator.next()
        if (comparator.compare(min, e) > 0) min = e
    }
    return min
}

/**
 * Performs the given [action] on each element and returns the collection itself afterwards.
 */
public inline fun <T, D : Dimension, C : MultiArray<T, D>> C.onEach(action: (T) -> Unit): C {
    return apply { for (element in this) action(element) }
}

/**
 * Splits the original collection into pair of lists,
 * where *first* list contains elements for which [predicate] yielded `true`,
 * while *second* list contains elements for which [predicate] yielded `false`.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.partition(predicate: (T) -> Boolean): Pair<NDArray<T, D1>, NDArray<T, D1>> {
    val first = ArrayList<T>()
    val second = ArrayList<T>()
    for (element in this) {
        if (predicate(element)) {
            first.add(element)
        } else {
            second.add(element)
        }
    }
    return Pair(first.toCommonNDArray(this.dtype), second.toCommonNDArray(this.dtype))
}

/**
 * Returns a 2-D ndarray of window segments of the specified size, sliding over this ndarray with the specified step.
 *
 * The last few arrays are filled with zeros if limit is false.
 * The [size] and [step] must be positive and can be greater than the number of elements in this ndarray.
 *
 * @param size the size and step must be positive and can be greater than the number of elements in this array
 * @param step the number of elements to move the window forward by on an each step, by default 1
 * @param limit sets a limit on the set of significant elements in the result, otherwise it fills in with zeros
 */
public fun <T, D : Dimension> MultiArray<T, D>.windowed(
    size: Int, step: Int = 1, limit: Boolean = true
): NDArray<T, D2> {
    require(size > 0 && step > 0) {
        if (size != step)
            "Both size $size and step $step must be greater than zero."
        else
            "size $size must be greater than zero."
    }

    val thisSize = this.size
    // No windows; the width is clamped to the number of elements, as it is for short arrays.
    if (thisSize == 0) return D2Array(initMemoryView<T>(0, this.dtype), 0, intArrayOf(0, 0), dim = D2)
    val rSize = min(thisSize, size)
    val rStep = min(thisSize, step)
    val resultCapacity = when {
        limit -> thisSize / rStep * rSize
        thisSize % rStep == 0 -> thisSize / rStep * rSize
        else -> (thisSize / rStep + 1) * rSize
    }
    val resData = initMemoryView<T>(resultCapacity, this.dtype)
    val thisNDArray = this.flatten()
    var index = 0
    var resIndex = 0
    while (index in 0 until thisSize) {
        for (i in 0 until rSize) {
            if (i + index >= thisSize) {
                resIndex++
                continue
            }
            resData[resIndex++] = thisNDArray[i + index]
        }
        index += rStep
    }
    return D2Array(resData, 0, intArrayOf(resultCapacity / rSize, rSize), dim = D2)
}

/**
 * Accumulates value starting with the first element and applying [operation] from left to right to current accumulator value and each element.
 */
public inline fun <S, D : Dimension, T : S> MultiArray<T, D>.reduce(operation: (acc: S, T) -> S): S {
    val iterator = this.iterator()
    if (!iterator.hasNext()) throw UnsupportedOperationException("Empty ndarray can't be reduced.")
    var accumulator: S = iterator.next()
    while (iterator.hasNext()) {
        accumulator = operation(accumulator, iterator.next())
    }
    return accumulator
}

/**
 * Accumulates value starting with the first element and applying [operation] from left to right
 * to current accumulator value and each element with its index in the original collection.
 * @param [operation] function that takes the index of an element, current accumulator value
 * and the element itself and calculates the next accumulator value.
 */
@JvmName("reduceD1Indexed")
public inline fun <S, T : S> MultiArray<T, D1>.reduceIndexed(operation: (index: Int, acc: S, T) -> S): S {
    val iterator = this.iterator()
    if (!iterator.hasNext()) throw UnsupportedOperationException("Empty ndarray can't be reduced.")
    var index = 1
    var accumulator: S = iterator.next()
    while (iterator.hasNext()) {
        accumulator = operation(checkIndexOverflow(index++), accumulator, iterator.next())
    }
    return accumulator
}

/**
 * Accumulates value starting with the first element and applying [operation] from left to right
 * to current accumulator value and each element with its index in the original collection.
 * @param [operation] function that takes the index of an element, current accumulator value
 * and the element itself and calculates the next accumulator value.
 */
@JvmName("reduceDNIndexed")
public inline fun <S, D : Dimension, T : S> MultiArray<T, D>.reduceMultiIndexed(operation: (index: IntArray, acc: S, T) -> S): S {
    val iterator = this.iterator()
    if (!iterator.hasNext()) throw UnsupportedOperationException("Empty ndarray can't be reduced.")
    val indexIter = this.multiIndices.iterator()
    var accumulator: S = iterator.next()
    if (indexIter.hasNext()) indexIter.next()
    while (iterator.hasNext() && indexIter.hasNext()) {
        accumulator = operation(indexIter.next(), accumulator, iterator.next())
    }
    return accumulator
}

/**
 * Accumulates value starting with the first element and applying [operation] from left to right to current accumulator value and each element. Returns null if the collection is empty.
 */
public inline fun <S, D : Dimension, T : S> MultiArray<T, D>.reduceOrNull(operation: (acc: S, T) -> S): S? {
    val iterator = this.iterator()
    if (!iterator.hasNext()) return null
    var accumulator: S = iterator.next()
    while (iterator.hasNext()) {
        accumulator = operation(accumulator, iterator.next())
    }
    return accumulator
}

/**
 * Returns a new array with elements in reverse iteration order.
 *
 * Always allocates a new contiguous array (not a view).
 *
 * ```
 * val a = mk.ndarray(mk[1, 2, 3])
 * a.reversed() // [3, 2, 1]
 * ```
 *
 * @return a new [NDArray] with the same shape but elements in reverse order.
 */
public fun <T, D : Dimension> MultiArray<T, D>.reversed(): NDArray<T, D> {
    if (size <= 1) return this.copy() as NDArray<T, D>
    val data = initMemoryView<T>(this.size, this.dtype)
    var index = this.size - 1
    for (element in this)
        data[index--] = element
    return NDArray(data, 0, this.shape.copyOf(), dim = this.dim)
}


/**
 * Returns a new 1D array of successive accumulation values, starting with [initial] and applying [operation]
 * from left to right to the current accumulator value and each element.
 *
 * Elements are visited in row-major order. The result holds `size + 1` values, so it is 1D whatever
 * the dimension of this array.
 *
 * ```
 * val a = mk.ndarray(mk[1, 2, 3, 4])
 * a.scan(0) { acc, v -> acc + v } // [0, 1, 3, 6, 10]
 * ```
 *
 * @param initial the starting accumulator value and the first element of the result; [R] must be a supported element type.
 * @param operation takes the current accumulator value and an element, and returns the next accumulator value.
 * @return a new [D1Array] of [initial] followed by one accumulated value per element; only [initial] if this array is empty.
 * @see [fold]
 * @see [scanMultiIndexed]
 */
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.scan(
    initial: R, operation: (acc: R, T) -> R
): D1Array<R> {
    val dataType = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(this.size + 1, dataType)
    data[0] = initial
    var index = 1
    var accumulator = initial
    for (element in this) {
        accumulator = operation(accumulator, element)
        data[index++] = accumulator
    }
    return D1Array(data, shape = intArrayOf(data.size), dim = D1)
}

/**
 * Returns a new 1D array of successive accumulation values, starting with [initial] and applying [operation]
 * from left to right to the current accumulator value and each element with its index.
 *
 * ```
 * val a = mk.ndarray(mk[1, 2, 3, 4])
 * a.scanIndexed(0) { i, acc, v -> acc + i * v } // [0, 0, 2, 8, 20]
 * ```
 *
 * @param initial the starting accumulator value and the first element of the result; [R] must be a supported element type.
 * @param operation takes the index of an element, starting from 0, the current accumulator value and the element,
 * and returns the next accumulator value.
 * @return a new [D1Array] of [initial] followed by one accumulated value per element; only [initial] if this array is empty.
 * @see [scan]
 * @see [foldIndexed]
 */
@JvmName("scanD1Indexed")
@Suppress("DuplicatedCode")
public inline fun <T, reified R : Any> MultiArray<T, D1>.scanIndexed(
    initial: R, operation: (index: Int, acc: R, T) -> R
): D1Array<R> {
    val dataType = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(this.size + 1, dataType)
    data[0] = initial
    var accumulator = initial
    forEachIndexed { index, element ->
        accumulator = operation(index, accumulator, element)
        data[index + 1] = accumulator
    }
    return D1Array(data, shape = intArrayOf(data.size), dim = D1)
}

/**
 * Returns a new 1D array of successive accumulation values, starting with [initial] and applying [operation]
 * from left to right to the current accumulator value and each element with its multi-dimensional index.
 *
 * Elements are visited in row-major order. The result holds `size + 1` values, so it is 1D whatever
 * the dimension of this array.
 *
 * ```
 * val a = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
 * a.scanMultiIndexed(0) { idx, acc, v -> if (idx[0] == idx[1]) acc + v else acc } // [0, 1, 1, 1, 5]
 * ```
 *
 * @param initial the starting accumulator value and the first element of the result; [R] must be a supported element type.
 * @param operation takes the multi-dimensional index of an element, the current accumulator value and the element,
 * and returns the next accumulator value.
 * @return a new [D1Array] of [initial] followed by one accumulated value per element; only [initial] if this array is empty.
 * @see [scan]
 * @see [foldMultiIndexed]
 */
@Suppress("DuplicatedCode")
public inline fun <T, D : Dimension, reified R : Any> MultiArray<T, D>.scanMultiIndexed(
    initial: R, operation: (index: IntArray, acc: R, T) -> R
): D1Array<R> {
    val dataType = DataType.ofKClass(R::class)
    val data = initMemoryView<R>(this.size + 1, dataType)
    data[0] = initial
    var count = 1
    var accumulator = initial
    val ndarrayIter = this.iterator()
    val indexIter = this.multiIndices.iterator()
    while (ndarrayIter.hasNext() && indexIter.hasNext()) {
        accumulator = operation(indexIter.next(), accumulator, ndarrayIter.next())
        data[count++] = accumulator
    }
    return D1Array(data, shape = intArrayOf(data.size), dim = D1)
}

/**
 * Returns a new array with elements sorted in ascending order.
 *
 * The underlying flat data is sorted, so multi-dimensional arrays are sorted in row-major order.
 * Always allocates via [deepCopy] (not a view).
 *
 * ```
 * val a = mk.ndarray(mk[3, 1, 2])
 * a.sorted() // [1, 2, 3]
 * ```
 *
 * @return a new [NDArray] with sorted elements.
 * @throws Exception if the element type is [ComplexFloat] or [ComplexDouble].
 */
public fun <T : Number, D : Dimension> MultiArray<T, D>.sorted(): NDArray<T, D> {
    val ret = this.deepCopy() as NDArray<T, D>
    when (this.dtype) {
        DataType.ByteDataType -> ret.data.getByteArray().sort()
        DataType.ShortDataType -> ret.data.getShortArray().sort()
        DataType.IntDataType -> ret.data.getIntArray().sort()
        DataType.LongDataType -> ret.data.getLongArray().sort()
        DataType.FloatDataType -> ret.data.getFloatArray().sort()
        DataType.DoubleDataType -> ret.data.getDoubleArray().sort()
        DataType.ComplexFloatDataType, DataType.ComplexDoubleDataType ->
            throw UnsupportedOperationException("Cannot sort an array of ${dtype.name}: complex numbers have no natural order.")
    }
    return ret
}

/**
 * Returns the sum of all elements in this array.
 */
public fun <T : Number, D : Dimension> MultiArray<T, D>.sum(): T = mk.math.sum(this)

/**
 * Returns the sum of all elements in this array, or zero if the array is empty.
 *
 * The real and imaginary parts are summed separately with compensated (Neumaier) summation.
 *
 * ```
 * val a = mk.ndarray(mk[ComplexFloat(1f, 2f), ComplexFloat(3f, -1f)])
 * a.sum() // 4.0+(1.0)i
 * ```
 */
public fun <D : Dimension> MultiArray<ComplexFloat, D>.sum(): ComplexFloat {
    val re = CompensatedFloatSum()
    val im = CompensatedFloatSum()
    if (consistent) {
        val flat = data.getComplexFloatArray().getFlatArray()
        for (i in flat.indices step 2) {
            re += flat[i]
            im += flat[i + 1]
        }
    } else {
        for (element in this) {
            re += element.re
            im += element.im
        }
    }
    return ComplexFloat(re.value, im.value)
}

/**
 * Returns the sum of all elements in this array, or zero if the array is empty.
 *
 * The real and imaginary parts are summed separately with compensated (Neumaier) summation.
 */
public fun <D : Dimension> MultiArray<ComplexDouble, D>.sum(): ComplexDouble {
    val re = CompensatedDoubleSum()
    val im = CompensatedDoubleSum()
    if (consistent) {
        val flat = data.getComplexDoubleArray().getFlatArray()
        for (i in flat.indices step 2) {
            re += flat[i]
            im += flat[i + 1]
        }
    } else {
        for (element in this) {
            re += element.re
            im += element.im
        }
    }
    return ComplexDouble(re.value, im.value)
}

/**
 * Returns the sum of all values produced by [selector] function applied to each element in the collection.
 */
// TODO: complex number
public inline fun <T : Number, D : Dimension> MultiArray<T, D>.sumBy(selector: (T) -> Int): Int {
    var sum = 0
    for (element in this) {
        sum += selector(element)
    }
    return sum
}

/**
 * Returns the sum of all values produced by [selector] function applied to each element in the collection.
 */
// TODO: complex number
@OptIn(ExperimentalTypeInference::class)
@OverloadResolutionByLambdaReturnType
public inline fun <T : Number, D : Dimension> MultiArray<T, D>.sumBy(selector: (T) -> Double): Double {
    var sum = 0.0
    for (element in this) {
        sum += selector(element)
    }
    return sum
}

/**
 * Returns the sum of all values produced by [selector] function applied to each element in the collection.
 */
// TODO: complex number
public inline fun <T, D : Dimension> MultiArray<T, D>.sumBy(selector: (T) -> ComplexFloat): ComplexFloat {
    var sum = ComplexFloat.zero
    for (element in this) {
        sum += selector(element)
    }
    return sum
}

/**
 * Returns the sum of all values produced by [selector] function applied to each element in the collection.
 */
public inline fun <T, D : Dimension> MultiArray<T, D>.sumBy(selector: (T) -> ComplexDouble): ComplexDouble {
    var sum = ComplexDouble.zero
    for (element in this) {
        sum += selector(element)
    }
    return sum
}

/**
 * Appends all elements to the given [destination] collection.
 */
public fun <T, D : Dimension, C : MutableCollection<in T>> MultiArray<T, D>.toCollection(destination: C): C {
    for (item in this) {
        destination.add(item)
    }
    return destination
}

/**
 * Returns a [HashSet] of all elements.
 */
public fun <T, D : Dimension> MultiArray<T, D>.toHashSet(): HashSet<T> {
    return toCollection(HashSet(mapCapacity(size)))
}

/**
 * Returns a [List] containing all elements.
 */
public fun <T, D : Dimension> MultiArray<T, D>.toList(): List<T> {
    return when (size) {
        0 -> emptyList()
        1 -> listOf(this.first())
        else -> this.toMutableList()
    }
}

/**
 * Returns a List<List<T>> containing all elements.
 */
public fun <T> MultiArray<T, D2>.toListD2(): List<List<T>> =
    List(shape[0]) { i ->
        List(shape[1]) { j ->
            this[i, j]
        }
    }

/**
 * Returns a List<List<List<T>>> containing all elements.
 */
public fun <T> MultiArray<T, D3>.toListD3(): List<List<List<T>>> =
    List(shape[0]) { i ->
        List(shape[1]) { j ->
            List(shape[2]) { k ->
                this[i, j, k]
            }
        }
    }

/**
 * Returns a List<List<List<List<T>>>> containing all elements.
 */
public fun <T> MultiArray<T, D4>.toListD4(): List<List<List<List<T>>>> =
    List(shape[0]) { i ->
        List(shape[1]) { j ->
            List(shape[2]) { k ->
                List(shape[3]) { l ->
                    this[i, j, k, l]
                }
            }
        }
    }

/** Returns a flat [IntArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<Int, D>.toIntArray(): IntArray {
    val result = IntArray(size)
    if (this.consistent) {
        data.getIntArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [Int] array to `Array<IntArray>`. */
public fun MultiArray<Int, D2>.toArray(): Array<IntArray> =
    Array(shape[0]) { i ->
        this[i].toIntArray()
    }


/** Converts a 3D [Int] array to `Array<Array<IntArray>>`. */
public fun MultiArray<Int, D3>.toArray(): Array<Array<IntArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toIntArray()
        }
    }


/** Converts a 4D [Int] array to `Array<Array<Array<IntArray>>>`. */
public fun MultiArray<Int, D4>.toArray(): Array<Array<Array<IntArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toIntArray()
            }
        }
    }


/** Returns a flat [LongArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<Long, D>.toLongArray(): LongArray {
    val result = LongArray(size)
    if (this.consistent) {
        data.getLongArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [Long] array to `Array<LongArray>`. */
public fun MultiArray<Long, D2>.toArray(): Array<LongArray> =
    Array(shape[0]) { i ->
        this[i].toLongArray()
    }


/** Converts a 3D [Long] array to `Array<Array<LongArray>>`. */
public fun MultiArray<Long, D3>.toArray(): Array<Array<LongArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toLongArray()
        }
    }


/** Converts a 4D [Long] array to `Array<Array<Array<LongArray>>>`. */
public fun MultiArray<Long, D4>.toArray(): Array<Array<Array<LongArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toLongArray()
            }
        }
    }


/** Returns a flat [FloatArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<Float, D>.toFloatArray(): FloatArray {
    val result = FloatArray(size)
    if (this.consistent) {
        data.getFloatArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [Float] array to `Array<FloatArray>`. */
public fun MultiArray<Float, D2>.toArray(): Array<FloatArray> =
    Array(shape[0]) { i ->
        this[i].toFloatArray()
    }


/** Converts a 3D [Float] array to `Array<Array<FloatArray>>`. */
public fun MultiArray<Float, D3>.toArray(): Array<Array<FloatArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toFloatArray()
        }
    }


/** Converts a 4D [Float] array to `Array<Array<Array<FloatArray>>>`. */
public fun MultiArray<Float, D4>.toArray(): Array<Array<Array<FloatArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toFloatArray()
            }
        }
    }


/** Returns a flat [DoubleArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<Double, D>.toDoubleArray(): DoubleArray {
    val result = DoubleArray(size)
    if (this.consistent) {
        data.getDoubleArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [Double] array to `Array<DoubleArray>`. */
public fun MultiArray<Double, D2>.toArray(): Array<DoubleArray> =
    Array(shape[0]) { i ->
        this[i].toDoubleArray()
    }


/** Converts a 3D [Double] array to `Array<Array<DoubleArray>>`. */
public fun MultiArray<Double, D3>.toArray(): Array<Array<DoubleArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toDoubleArray()
        }
    }


/** Converts a 4D [Double] array to `Array<Array<Array<DoubleArray>>>`. */
public fun MultiArray<Double, D4>.toArray(): Array<Array<Array<DoubleArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toDoubleArray()
            }
        }
    }


/** Returns a flat [ComplexFloatArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<ComplexFloat, D>.toComplexFloatArray(): ComplexFloatArray {
    val result = ComplexFloatArray(size)
    if (this.consistent) {
        data.getComplexFloatArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [ComplexFloat] array to `Array<ComplexFloatArray>`. */
public fun MultiArray<ComplexFloat, D2>.toArray(): Array<ComplexFloatArray> =
    Array(shape[0]) { i ->
        this[i].toComplexFloatArray()
    }


/** Converts a 3D [ComplexFloat] array to `Array<Array<ComplexFloatArray>>`. */
public fun MultiArray<ComplexFloat, D3>.toArray(): Array<Array<ComplexFloatArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toComplexFloatArray()
        }
    }


/** Converts a 4D [ComplexFloat] array to `Array<Array<Array<ComplexFloatArray>>>`. */
public fun MultiArray<ComplexFloat, D4>.toArray(): Array<Array<Array<ComplexFloatArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toComplexFloatArray()
            }
        }
    }


/** Returns a flat [ComplexDoubleArray] containing all elements in iteration order. */
public fun <D : Dimension> MultiArray<ComplexDouble, D>.toComplexDoubleArray(): ComplexDoubleArray {
    val result = ComplexDoubleArray(size)
    if (this.consistent) {
        data.getComplexDoubleArray().copyInto(result)
    } else {
        var index = 0
        for (element in this)
            result[index++] = element
    }
    return result
}

/** Converts a 2D [ComplexDouble] array to `Array<ComplexDoubleArray>`. */
public fun MultiArray<ComplexDouble, D2>.toArray(): Array<ComplexDoubleArray> =
    Array(shape[0]) { i ->
        this[i].toComplexDoubleArray()
    }


/** Converts a 3D [ComplexDouble] array to `Array<Array<ComplexDoubleArray>>`. */
public fun MultiArray<ComplexDouble, D3>.toArray(): Array<Array<ComplexDoubleArray>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            this[i, j].toComplexDoubleArray()
        }
    }


/** Converts a 4D [ComplexDouble] array to `Array<Array<Array<ComplexDoubleArray>>>`. */
public fun MultiArray<ComplexDouble, D4>.toArray(): Array<Array<Array<ComplexDoubleArray>>> =
    Array(shape[0]) { i ->
        Array(shape[1]) { j ->
            Array(shape[2]) { k ->
                this[i, j, k].toComplexDoubleArray()
            }
        }
    }


/**
 * Returns a [MutableList] filled with all elements of this collection.
 */
public fun <T, D : Dimension> MultiArray<T, D>.toMutableList(): MutableList<T> {
    return toCollection(ArrayList())
}

/**
 * Returns a mutable set containing all distinct elements from the given collection.
 *
 * The returned set preserves the element iteration order of the original collection.
 */
public fun <T, D : Dimension> MultiArray<T, D>.toMutableSet(): MutableSet<T> {
    return toCollection(LinkedHashSet())
}

/**
 * Returns a [Set] of all elements.
 *
 * The returned set preserves the element iteration order of the original collection.
 */
public fun <T, D : Dimension> MultiArray<T, D>.toSet(): Set<T> {
    return when (size) {
        0 -> emptySet()
        1 -> setOf(this.first())
        else -> toCollection(LinkedHashSet(mapCapacity(size)))
    }
}

/**
 * Controls how data is copied during type conversion with [toType].
 *
 * - [FULL] — copies the entire backing buffer including non-meaningful elements (preserves offset and strides).
 * - [MEANINGFUL] — copies only the elements visible through the view (produces a contiguous result).
 */
public enum class CopyStrategy { FULL, MEANINGFUL }

/**
 * Converts this array's element type to [O], returning a new array.
 *
 * Numeric-to-numeric, numeric-to-complex, and complex-to-complex conversions are supported.
 * If the target type is the same as the current type, the array is copied according to [copy].
 * Pass `_` for [T] and [D] to infer them; an [NDArray] also has `toType<O>()`.
 *
 * ```
 * val m = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
 * m[0].toType<_, Double, _>() // [1.0, 2.0]
 * ```
 *
 * @param copy whether to copy the full backing buffer or only meaningful elements.
 * @return a new [NDArray] with element type [O].
 * @throws UnsupportedOperationException if [O] has no [DataType], or if this array is complex and [O] is numeric.
 * @see [CopyStrategy]
 */
public inline fun <T, reified O : Any, D : Dimension> MultiArray<T, D>.toType(copy: CopyStrategy = CopyStrategy.FULL): NDArray<O, D> {
    val dtype = DataType.ofKClass(O::class)
    return this.toType(dtype, copy)
}

/**
 * Converts this array's element type to the given [dtype], returning a new array.
 *
 * @param dtype the target [DataType].
 * @param copy whether to copy the full backing buffer or only meaningful elements.
 * @return a new [NDArray] with the specified element type.
 * @throws UnsupportedOperationException if this array is complex and [dtype] is a numeric type.
 * @see [CopyStrategy]
 */
public fun <T, O : Any, D : Dimension> MultiArray<T, D>.toType(
    dtype: DataType,
    copy: CopyStrategy = CopyStrategy.FULL
): NDArray<O, D> {
    if (this.dtype == dtype) {
        return (if (copy == CopyStrategy.FULL) this.copy() else this.deepCopy()) as NDArray<O, D>
    }

    val size: Int
    val iterData: Iterator<T>
    val offset: Int
    val strides: IntArray

    if (copy == CopyStrategy.FULL) {
        size = this.data.size
        iterData = this.data.iterator()
        offset = this.offset
        strides = this.strides.copyOf()
    } else {
        size = this.size
        iterData = this.iterator()
        offset = 0
        strides = computeStrides(this.shape)
    }

    val isNumber = this.dtype.isNumber()
    val view = initMemoryView<O>(size, dtype)

    when {
        isNumber && dtype == DataType.FloatDataType -> {
            val d = view.getFloatArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toFloat()
                }
            }
        }
        isNumber && dtype == DataType.DoubleDataType -> {
            val d = view.getDoubleArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toDouble()
                }
            }
        }
        isNumber && dtype == DataType.IntDataType -> {
            val d = view.getIntArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toInt()
                }
            }
        }
        isNumber && dtype == DataType.LongDataType -> {
            val d = view.getLongArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toLong()
                }
            }
        }
        !isNumber && dtype == DataType.ComplexFloatDataType -> {
            val d = view.getComplexFloatArray()
            var count = 0
            (iterData as Iterator<ComplexDouble>).apply {
                while (hasNext()) {
                    val c = next()
                    d[count++] = ComplexFloat(c.re, c.im)
                }
            }
        }
        !isNumber && dtype == DataType.ComplexDoubleDataType -> {
            val d = view.getComplexDoubleArray()
            var count = 0
            (iterData as Iterator<ComplexFloat>).apply {
                while (hasNext()) {
                    val c = next()
                    d[count++] = ComplexDouble(c.re, c.im)
                }
            }
        }
        isNumber && dtype == DataType.ComplexFloatDataType -> {
            val d = view.getComplexFloatArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = ComplexFloat(next(), 0f)
                }
            }
        }
        isNumber && dtype == DataType.ComplexDoubleDataType -> {
            val d = view.getComplexDoubleArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = ComplexDouble(next(), 0.0)
                }
            }
        }
        isNumber && dtype == DataType.ShortDataType -> {
            val d = view.getShortArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toShort()
                }
            }
        }
        isNumber && dtype == DataType.ByteDataType -> {
            val d = view.getByteArray()
            var count = 0
            (iterData as Iterator<Number>).apply {
                while (hasNext()) {
                    d[count++] = next().toByte()
                }
            }
        }
        else -> throw UnsupportedOperationException("Cannot convert an array of ${this.dtype.name} to ${dtype.name}.")
    }
    return NDArray(view, offset, this.shape.copyOf(), strides, this.dim)
}

/** Computes the initial capacity for a [HashMap] that will hold [size] elements without rehashing. */
@PublishedApi
internal fun mapCapacity(size: Int): Int {
    return when {
        size < 3 -> size + 1
        size < 1 shl (Int.SIZE_BITS - 2) -> ((size / 0.75F) + 1.0F).toInt()
        else -> Int.MAX_VALUE
    }
}

/** Returns [index] if non-negative, throws [ArithmeticException] on overflow. */
@PublishedApi
internal inline fun checkIndexOverflow(index: Int): Int {
    if (index < 0) throw ArithmeticException("Index overflow has happened.")
    return index
}

/**
 * Returns the dtype for [elements] of type [T]. A [T] that names an element type wins, because on JS a whole-valued
 * `Double` is an `Int` at runtime; an abstract [T] such as `Number` falls back to the runtime class of the first element.
 */
@PublishedApi
internal inline fun <reified T : Any> inferDataType(elements: List<T>): DataType =
    DataType.entries.firstOrNull { it.clazz == T::class }
        ?: elements.firstOrNull()?.let { DataType.of(it) }
        ?: DataType.ofKClass(T::class)

/**
 * Neumaier summation of [Float] values; [value] is the sum so far.
 *
 * When a partial sum overflows, the state is halved and later values are scaled by [scale],
 * so the result overflows only if the sum itself does.
 */
private class CompensatedFloatSum {
    private var sum = 0f
    private var compensation = 0f
    private var scale = 1f

    val value: Float
        get() = (if (compensation.isFinite()) sum + compensation else sum) / scale

    operator fun plusAssign(x: Float) {
        var y = x * scale
        var t = sum + y
        if (t.isInfinite() && sum.isFinite() && y.isFinite()) {
            sum /= 2
            compensation /= 2
            scale /= 2
            y = x * scale
            t = sum + y
        }
        compensation += if (abs(sum) >= abs(y)) sum - t + y else y - t + sum
        sum = t
    }
}

/**
 * Neumaier summation of [Double] values; [value] is the sum so far.
 *
 * When a partial sum overflows, the state is halved and later values are scaled by [scale],
 * so the result overflows only if the sum itself does.
 */
private class CompensatedDoubleSum {
    private var sum = 0.0
    private var compensation = 0.0
    private var scale = 1.0

    val value: Double
        get() = (if (compensation.isFinite()) sum + compensation else sum) / scale

    operator fun plusAssign(x: Double) {
        var y = x * scale
        var t = sum + y
        if (t.isInfinite() && sum.isFinite() && y.isFinite()) {
            sum /= 2
            compensation /= 2
            scale /= 2
            y = x * scale
            t = sum + y
        }
        compensation += if (abs(sum) >= abs(y)) sum - t + y else y - t + sum
        sum = t
    }
}
