import org.jetbrains.kotlin.gradle.plugin.mpp.KotlinNativeTarget
import org.jetbrains.kotlin.gradle.tasks.CInteropProcess
import org.jetbrains.kotlin.konan.target.Family.LINUX
import org.jetbrains.kotlinx.multik.builds.SyncIntoSubdirectory
import org.jetbrains.kotlinx.multik.builds.SyncJniLibs

plugins {
    id("multik.host-native-kmp")
    id("multik.cmake-build")
    id("multik.publishing")
}

val hostTargetName = (project.extra["hostNativeTarget"] as KotlinNativeTarget).name

kotlin {
    jvm {
        val jvmTest by tasks.getting(Test::class) {
            systemProperty("java.library.path", "$projectDir/build/cmake-build")
        }
        val jvmJar by tasks.getting(Jar::class) {
            dependsOn("copyNativeLibs")
            from("$projectDir/build/libs") {
                include("libmultik_jni-linuxX64.so")
                into("lib/linuxX64")
            }
            from("$projectDir/build/libs") {
                include("libmultik_jni-macosArm64.dylib")
                into("lib/macosArm64")
            }
            from("$projectDir/build/libs") {
                include("libmultik_jni-mingwX64.dll")
                into("lib/mingwX64")
            }
        }
    }

    android {
        // AGP drops META-INF/NOTICE from Java resources by default, but the AAR bundles OpenBLAS and must keep it.
        packaging.resources.excludes -= "/META-INF/NOTICE"

        optimization {
            consumerKeepRules.apply {
                publish = true
                file("consumer-rules.pro")
            }
        }
    }

    targets.withType<KotlinNativeTarget>().configureEach {
        val isHostTarget = name == hostTargetName
        compilations.getByName("main") {
            cinterops.create("libmultik") {
                val cinteropDir = "${projectDir}/cinterop"
                val headersDir = "${projectDir}/multik_jni/src/main/headers"

                definitionFile.set(project.file("$cinteropDir/libmultik.def"))
                headers("$headersDir/mk_math.h", "$headersDir/mk_linalg.h", "$headersDir/mk_stat.h")
                includeDirs.allHeaders(headersDir)

                if (isHostTarget) {
                    val cppDir = "${projectDir}/multik_jni/src/main/cpp"
                    val cmakeBuildDir = "${projectDir}/build/cmake-build"
                    val openblasIncludeDir = "$cmakeBuildDir/openblas-install/include"

                    includeDirs.allHeaders(openblasIncludeDir)

                    extraOpts("-libraryPath", "$cmakeBuildDir/openblas-install/lib")
                    extraOpts("-libraryPath", cmakeBuildDir)
                    extraOpts("-staticLibrary", "libopenblas.a")
                    extraOpts("-staticLibrary", "libmultik_gfortran_runtime.a")

                    if (konanTarget.family == LINUX) {
                        compilerOpts("-DFORCE_OPENBLAS_COMPLEX_STRUCT=1")
                    }

                    extraOpts("-Xccall-mode", "indirect")

                    extraOpts("-Xsource-compiler-option", "-std=c++14")
                    extraOpts("-Xsource-compiler-option", "-O3")
                    extraOpts("-Xsource-compiler-option", "-I$headersDir")
                    extraOpts("-Xsource-compiler-option", "-I$openblasIncludeDir")
                    if (konanTarget.family == LINUX) {
                        extraOpts("-Xsource-compiler-option", "-DFORCE_OPENBLAS_COMPLEX_STRUCT=1")
                    }

                    extraOpts("-Xcompile-source", "$cppDir/mk_math.cpp")
                    extraOpts("-Xcompile-source", "$cppDir/mk_linalg.cpp")
                    extraOpts("-Xcompile-source", "$cppDir/mk_stat.cpp")
                }
            }
        }
    }

    sourceSets {
        commonMain {
            dependencies {
                api(project(":multik-core"))
            }
        }
        commonTest {
            dependencies {
                implementation(kotlin("test"))
            }
        }
    }
}

tasks.withType(CInteropProcess::class.java).configureEach {
    if (name.contains(hostTargetName, ignoreCase = true)) {
        dependsOn("build_cmake")
    }
}

// NOTICE carries the OpenBLAS attribution, so the JVM jar and the AAR, which both bundle the library, ship it.
val noticeResources = tasks.register<SyncIntoSubdirectory>("noticeResources") {
    files.from(rootProject.layout.projectDirectory.file("NOTICE"))
    subdirectory = "META-INF"
    outputDir = layout.buildDirectory.dir("generated/notice")
}

val androidAbis = mapOf(
    "androidArm64" to "arm64-v8a",
    "androidArm32" to "armeabi-v7a",
    "androidX64" to "x86_64",
)

// The Android libraries are built by build-native.yml, not by build_cmake. Like the desktop libraries in jvmJar,
// they are picked up from build/libs. AndroidLoader loads one name on every ABI, and Android picks the ABI.
val androidJniLibs = tasks.register<SyncJniLibs>("androidJniLibs") {
    androidAbis.forEach { (target, abi) ->
        files.from(layout.buildDirectory.file("libs/libmultik_jni-$target.so"))
        abiByFileName.put("libmultik_jni-$target.so", abi)
    }
    libraryFileName = "libmultik_jni.so"
    outputDir = layout.buildDirectory.dir("generated/jniLibs")
}

kotlin.sourceSets.named("jvmMain") {
    resources.srcDir(noticeResources.flatMap { it.outputDir })
}

androidComponents {
    onVariants { variant ->
        variant.sources.resources?.addGeneratedSourceDirectory(noticeResources, SyncIntoSubdirectory::outputDir)
        variant.sources.jniLibs?.addGeneratedSourceDirectory(androidJniLibs, SyncJniLibs::outputDir)
    }
}
