# Multik on JavaScript

<web-summary>
Run Multik in Kotlin/JS projects with the pure Kotlin engine.
Learn which dependencies to use and where to find platform-specific details.
</web-summary>

<card-summary>
Multik works on Kotlin/JS using the Kotlin engine.
Use the same NDArray API in browser or Node.js targets.
</card-summary>

<link-summary>
Use Multik in Kotlin/JS with the Kotlin engine.
</link-summary>

## Overview

Multik supports Kotlin/JS with the **KOTLIN** engine.
This provides a consistent NDArray API for browser and Node.js targets.

## Engine availability

- **KOTLIN** only. `NATIVE` (OpenBLAS) is not available on JS.

## Dependencies

For Kotlin/JS projects:

- Use `multik-core` in `commonMain`.
- Add `multik-kotlin` (or `multik-default`) for the JS target.

See [](installation.md) for Gradle examples.

> **Notes:**
> - Prefer smaller array sizes for interactive or UI-driven work.
> - For heavy computation, consider running the workload on JVM or Native.

## Float precision {id="float-precision"}

JavaScript has no 32-bit floating-point type, so in Kotlin/JS a `Float` is a JavaScript `number`:
`Float` literals, `toFloat()`, and `Float` arithmetic keep 64-bit precision.
A `FloatArray`, in contrast, is a `Float32Array` and rounds every value it stores to 32 bits.

An NDArray of `Float` keeps its elements in a `FloatArray`, so on JS the elements differ from the literals they were
created from:

```kotlin
val a = mk.ndarray(floatArrayOf(34.2f, 13.4f))
a[0] == 34.2f // false on JS: a[0] is 34.20000076293945
println(a)    // [34.20000076293945, 13.399999618530273] on JS, [34.2, 13.4] on other platforms
```

Any `FloatArray` behaves this way on Kotlin/JS, with or without Multik.

- To compare `Float` elements exactly, compare them with values that also went through a `FloatArray`,
  such as `floatArrayOf(34.2f, 13.4f)`, or compare with a tolerance.
- If results must match the literals, use `Double` arrays.

Kotlin/WASM has a 32-bit `Float` and is not affected.

<seealso style="cards" title="Next steps">
<category ref="user-guide">
  <a href="multik-on-WASM.md" summary="Use Multik in Kotlin/WASM targets."/>
  <a href="multik-on-different-platforms.md" summary="Overview of Multik targets and engine availability."/>
  <a href="engines-of-multik.md" summary="Understand DEFAULT, KOTLIN, and NATIVE engines."/>
</category>
<category ref="get-start">
  <a href="installation.md" summary="Add Multik dependencies to your project."/>
  <a href="multik-on-different-platforms.md" summary="Full list of Kotlin target presets supported by Multik."/>
</category>
</seealso>
