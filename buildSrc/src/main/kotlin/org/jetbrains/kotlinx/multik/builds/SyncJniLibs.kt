package org.jetbrains.kotlinx.multik.builds

import org.gradle.api.DefaultTask
import org.gradle.api.file.ConfigurableFileCollection
import org.gradle.api.file.DirectoryProperty
import org.gradle.api.file.FileSystemOperations
import org.gradle.api.provider.MapProperty
import org.gradle.api.provider.Property
import org.gradle.api.tasks.Input
import org.gradle.api.tasks.InputFiles
import org.gradle.api.tasks.OutputDirectory
import org.gradle.api.tasks.PathSensitive
import org.gradle.api.tasks.PathSensitivity
import org.gradle.api.tasks.TaskAction
import javax.inject.Inject

/**
 * Syncs [files] into the layout AGP expects for JNI libraries: `<outputDir>/<abi>/<libraryFileName>`.
 *
 * [abiByFileName] maps the name of each file to its ABI. Missing files are skipped.
 */
abstract class SyncJniLibs : DefaultTask() {
    @get:InputFiles
    @get:PathSensitive(PathSensitivity.NAME_ONLY)
    abstract val files: ConfigurableFileCollection

    @get:Input
    abstract val abiByFileName: MapProperty<String, String>

    @get:Input
    abstract val libraryFileName: Property<String>

    @get:OutputDirectory
    abstract val outputDir: DirectoryProperty

    @get:Inject
    abstract val fs: FileSystemOperations

    @TaskAction
    fun sync() {
        val abis = abiByFileName.get()
        val fileName = libraryFileName.get()
        fs.sync {
            into(outputDir)
            files.filter { it.isFile }.forEach { file ->
                from(file) {
                    into(abis.getValue(file.name))
                    rename { fileName }
                }
            }
        }
    }
}
