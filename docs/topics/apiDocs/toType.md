# toType

<!---IMPORT samples.docs.apiDocs.ArrayOperations-->

<web-summary>
API reference for toType() — converts NDArray element type to a different numeric type
(e.g. Int to Double).
</web-summary>

<card-summary>
Convert NDArray element type — e.g. Int to Double, Float to Long.
</card-summary>

<link-summary>
toType() — element type conversion for NDArrays.
</link-summary>

Converts the element type of the array to a different numeric type (e.g. `Int` to `Double`),
returning a new array with the same shape. The result never shares data with the source;
the `CopyStrategy` parameter controls whether the whole backing buffer or only the visible elements are copied.
On an `NDArray`, pass only the target type. On any other `MultiArray`, such as a slice, also pass the
source type and the dimension, or `_` to let the compiler infer them.

## Signatures

```kotlin
// members of NDArray<T, D>
inline fun <reified O : Any> toType(copy: CopyStrategy = CopyStrategy.FULL): NDArray<O, D>

fun <O : Any> toType(dtype: DataType, copy: CopyStrategy = CopyStrategy.FULL): NDArray<O, D>

// extensions of MultiArray<T, D>
inline fun <T, reified O : Any, D : Dimension> MultiArray<T, D>.toType(
    copy: CopyStrategy = CopyStrategy.FULL
): NDArray<O, D>

fun <T, O : Any, D : Dimension> MultiArray<T, D>.toType(
    dtype: DataType,
    copy: CopyStrategy = CopyStrategy.FULL
): NDArray<O, D>
```

## Parameters

| Parameter | Type           | Description                                                           |
|-----------|----------------|-----------------------------------------------------------------------|
| `O`       | (reified type) | Target element type.                                                  |
| `dtype`   | `DataType`     | Target type as a `DataType` enum value.                               |
| `copy`    | `CopyStrategy` | `FULL` (default) copies the whole backing buffer; `MEANINGFUL` copies only the visible elements. |

**Returns:** `NDArray<O, D>` — a new array with the same shape and converted element type.

**Throws:** `UnsupportedOperationException` if a complex array is converted to a numeric type, or if the target type
has no `DataType`.

## Example

<!---FUN toType_example-->

```kotlin
val ints = mk.ndarray(mk[1, 2, 3])

val doubles = ints.toType<Double>()
// D1Array<Double> [1.0, 2.0, 3.0]

val floats = ints.toType<Float>(DataType.FloatDataType)
// D1Array<Float> [1.0, 2.0, 3.0]

val longs = ints[0..1].toType<_, Long, _>() // a slice is a MultiArray
// D1Array<Long> [1, 2]
```

<!---END-->

## Pitfalls

* Narrowing conversions (e.g. `Double` to `Int`) truncate values — `2.9` becomes `2`.
  Out-of-range floating-point values saturate when converted to `Int` or `Long`; to `Short` or `Byte` they are
  converted through `Int`, so they wrap: `128.0` becomes `-128`. Out-of-range integer values wrap.
* When source and target types match, a copy is still made.
* With `dtype`, the type argument `O` must match `dtype`; it is not checked.

<seealso style="cards">
<category ref="api-docs">
  <a href="toPrimitiveArray.md" summary="Convert to a Kotlin primitive array."/>
  <a href="map.md" summary="Transform elements with a custom function."/>
  <a href="type.md" summary="NDArray type system reference."/>
</category>
</seealso>
