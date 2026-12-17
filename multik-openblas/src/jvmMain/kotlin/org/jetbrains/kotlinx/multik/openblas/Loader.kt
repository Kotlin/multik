package org.jetbrains.kotlinx.multik.openblas

import java.io.FileNotFoundException
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.LinkOption
import java.nio.file.Path
import java.nio.file.Paths

internal actual fun libLoader(name: String): Loader = JvmLoader(name)

private const val TEMP_DIR_PREFIX = "jni_multik"

// Copies younger than this may belong to a run that has not loaded them yet.
private const val STALE_COPY_AGE_MILLIS = 60_000L

internal class JvmLoader(private val name: String) : Loader {
    override val isLoaded: Boolean
        get() = _isLoaded

    @Volatile
    private var _isLoaded: Boolean = false

    private val lock = Any()

    private val os: String
        get() {
            val osProperty: String = System.getProperty("os.name").lowercase()
            return when {
                osProperty.contains("mac") -> "macos"
                osProperty.contains("nux") -> "linux"
                osProperty.contains("win") -> "mingw"
                else -> error("Unsupported operating system: $osProperty")
            }
        }

    private val arch: String
        get() = when (val arch: String = System.getProperty("os.arch").lowercase()) {
            "amd64", "x86_64", "x86-64", "x64" -> "X64"
            "arm64", "aarch64", "armv8" -> "Arm64"
            else -> error("Unsupported architecture: $arch")
        }

    // Resolved lazily: on an unsupported platform os/arch throw, and load() reports that as a failed load.
    private val nativeNameLib by lazy {
        buildString {
            if (os == "mingw")
                append("lib")
            append(name)
            append('-')
            append(os)
            append(arch)
        }
    }

    private val prefixPath by lazy {
        when (os) {
            "linux" -> "lib/linuxX64/"
            "macos" -> "lib/macosArm64/"
            else -> "lib/mingwX64/"
        }
    }

    override fun load(): Boolean {
        synchronized(lock) {
            if (_isLoaded) return true

            return try {
                val resource = System.mapLibraryName(nativeNameLib)
                val inputStream = Loader::class.java.classLoader.getResourceAsStream("$prefixPath$resource")
                if (inputStream != null) {
                    inputStream.use { loadCopy(it, resource) }
                } else {
                    System.loadLibrary(nativeNameLib)
                }
                _isLoaded = true
                true
            } catch (e: FileNotFoundException) {
                println("Library file not found: ${e.message}")
                false
            } catch (e: SecurityException) {
                println("No access to the library file: ${e.message}")
                false
            } catch (e: Throwable) {
                println("Unknown error: ${e.message}")
                false
            }
        }
    }

    // A loaded library outlives its file on Linux and macOS. Windows keeps the file of a loaded DLL,
    // so a later run deletes it.
    private fun loadCopy(input: InputStream, fileName: String) {
        val tempDir = Paths.get(System.getProperty("java.io.tmpdir"))
        if (os == "mingw") deleteStaleCopies(tempDir, fileName)
        val dir = Files.createTempDirectory(tempDir, TEMP_DIR_PREFIX)
        try {
            val file = dir.resolve(fileName)
            Files.copy(input, file)
            System.load(file.toString())
        } finally {
            deleteCopy(dir, fileName)
        }
    }

    override fun manualLoad(javaPath: String?): Boolean {
        synchronized(lock) {
            if (_isLoaded) return true

            return try {
                if (javaPath.isNullOrEmpty()) {
                    System.loadLibrary(nativeNameLib)
                } else {
                    val libFullName = System.mapLibraryName(nativeNameLib)
                    val fullPath = if (os == "win") "$javaPath\\$libFullName" else "$javaPath/$libFullName"
                    System.load(fullPath)
                }
                _isLoaded = true
                true
            } catch (e: FileNotFoundException) {
                println("Library file not found: ${e.message}")
                false
            } catch (e: SecurityException) {
                println("No access to the library file: ${e.message}")
                false
            } catch (e: Throwable) {
                println("Unknown error: ${e.message}")
                false
            }
        }
    }
}

/** Deletes [fileName] in [dir], then [dir]. Does nothing if that fails, as for a DLL loaded on Windows. */
private fun deleteCopy(dir: Path, fileName: String) {
    try {
        Files.deleteIfExists(dir.resolve(fileName))
        Files.deleteIfExists(dir)
    } catch (_: Exception) { }
}

/** Deletes the copies that earlier runs on Windows could not delete. Copies still loaded stay. */
private fun deleteStaleCopies(tempDir: Path, fileName: String) {
    val cutoff = System.currentTimeMillis() - STALE_COPY_AGE_MILLIS
    try {
        Files.newDirectoryStream(tempDir, "$TEMP_DIR_PREFIX*").use { dirs ->
            for (dir in dirs) {
                if (Files.isDirectory(dir, LinkOption.NOFOLLOW_LINKS) &&
                    Files.getLastModifiedTime(dir, LinkOption.NOFOLLOW_LINKS).toMillis() < cutoff
                ) {
                    deleteCopy(dir, fileName)
                }
            }
        }
    } catch (_: Exception) { }
}
