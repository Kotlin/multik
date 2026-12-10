# Type casting

<!---IMPORT samples.docs.userGuide.TypeCasting-->

<web-summary>
Learn how to change ndarray element types in Multik using `toType`.
Understand the difference between full and meaningful copies when converting types.
</web-summary>

<card-summary>
Convert ndarrays between numeric and complex types with `toType`.
Choose copy strategies to control memory and views.
</card-summary>

<link-summary>
Cast ndarrays between numeric types and control copying with `toType`.
</link-summary>

## Overview

Type casting changes the dtype of an ndarray while preserving its shape and dimension.
Multik converts elements with `toType`:

* `toType<O>()` on `NDArray` takes only the target type `O`.
* `toType<T, O, D>()` works on any `MultiArray`, such as a row returned by indexing.

Both create a new array with converted element values.

> `asType` is deprecated. It converts elements the same way; use `toType` instead.
> {style="note"}

## `toType` on NDArray

Pass the target type to convert an `NDArray`. Shape and dimension are preserved.

<!---FUN toType_example-->

```kotlin
val a = mk.ndarray(mk[1, 2, 3])
val b = a.toType<Double>()
// dtype is Double, values are [1.0, 2.0, 3.0]
```

<!---END-->

You can also pass a `DataType`:

<!---FUN dataType_example-->

```kotlin
val a = mk.ndarray(mk[1, 2, 3])
val c = a.toType<Float>(DataType.FloatDataType)
```

<!---END-->

## `toType` on MultiArray

Indexing, slicing, and `flatten()` return a `MultiArray`, which has no `toType<O>()`.
Its `toType` takes the source type, the target type, and the dimension; write `_` for the ones the compiler can infer:

<!---FUN multiArray_toType_example-->

```kotlin
val m = mk.ndarray(mk[mk[1, 2], mk[3, 4]])
val row = m[0] // MultiArray<Int, D1>
val d = row.toType<_, Double, _>()
```

<!---END-->

### Copy strategies

`toType` accepts a `CopyStrategy`:

* `CopyStrategy.FULL` (default) copies the entire underlying storage.
* `CopyStrategy.MEANINGFUL` copies only the visible elements of the array.

<!---FUN view_copy_example-->

```kotlin
val view = m[0] // view of the first row

val fullCopy = view.toType<_, Double, _>(CopyStrategy.FULL)
val meaningfulCopy = view.toType<_, Double, _>(CopyStrategy.MEANINGFUL)
```

<!---END-->

Use `MEANINGFUL` when you want to materialize just the data visible through a view.
Use `FULL` when you want to preserve the full underlying storage layout.

## Casting to complex types

Numeric arrays can be converted to complex types; the imaginary part is set to zero:

<!---FUN casting_to_complex_example-->

```kotlin
val real = mk.ndarray(mk[1.0, 2.0])
val complex = real.toType<ComplexDouble>()
```

<!---END-->

Conversions between complex types are supported as well.

## Notes and tips

* Casting always creates a new array; it does not modify the original.
* Numbers are converted like Kotlin's `toInt()`, `toDouble()`, and the other `Number` conversions, so `2.9` becomes `2`.
* When the dtype is already the target type, `toType` returns a copy based on the chosen strategy.

<seealso style="cards" title="Next steps">
<category ref="user-guide">
  <a href="creating-multidimensional-arrays.md" summary="Build ndarrays from literals, collections, primitives, and factories."/>
  <a href="shape-manipulation.md" summary="Reshape, transpose, squeeze, and combine arrays."/>
  <a href="input-and-output.md" summary="Convert arrays and use file I/O on the JVM and Android."/>
</category>
</seealso>
