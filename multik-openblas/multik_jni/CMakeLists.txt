cmake_minimum_required(VERSION 3.24)
project(multik_jni)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(PLATFORM ${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR})

if (NOT DEFINED TARGET_OS)
    set(TARGET_OS ${PLATFORM})
endif ()

#### PARAMETERS FOR OPENBLAS ####
set(OPENBLAS_VERSION 0.3.34)

if (${TARGET_OS} STREQUAL "mingwX64" OR ${CMAKE_SYSTEM_NAME} STREQUAL "Windows")
    set(URL_OPENBLAS "https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/OpenBLAS-${OPENBLAS_VERSION}-x64.zip")
else ()
    set(URL_OPENBLAS "https://github.com/OpenMathLib/OpenBLAS/archive/v${OPENBLAS_VERSION}.zip")
endif ()

set(CC ${CMAKE_C_COMPILER})
set(HOSTCC ${CC})
set(BINARY 64)
set(F_COMPILER GFORTRAN)
set(USE_OPENMP 0)
set(NUM_THREADS 64)
set(OPENBLAS_CFLAGS "-DGETRF_MEM_ALLOC_THRESHOLD=0")
set(DYNAMIC_LIST )
set(NOFORTRAN 0)
set(TARGET_CPU )

set(ANDROID_TARGETS androidArm64 androidArm32 androidX64)

if(TARGET_OS IN_LIST ANDROID_TARGETS)
    set(suffix ${TARGET_OS})
    set(HOSTCC gcc)
    set(RANLIB llvm-ranlib)
    set(AR llvm-ar)
    set(NOFORTRAN 1)
    if(${TARGET_OS} STREQUAL "androidArm64")
        set(TARGET_CPU ARMV8)
    elseif(${TARGET_OS} STREQUAL "androidArm32")
        set(BINARY 32)
        set(TARGET_CPU ARMV7)
        # armeabi-v7a uses softfp. Without this, OpenBLAS also links libm_hard, which the NDK lacks.
        set(ARM_SOFTFP_ABI 1)
    else()
        # NEHALEM needs nothing beyond SSE4.2, the baseline of the x86_64 Android ABI.
        set(TARGET_CPU NEHALEM)
    endif()
elseif(${TARGET_OS} STREQUAL "linuxX64")
    set(suffix linuxX64)
    set(FC "gfortran -m64")
    set(FEXTRALIB -lgfortran)
    set(NO_AVX512 0)
    set(DYNAMIC_ARCH 1)
elseif (${TARGET_OS} STREQUAL "macosArm64" OR ${PLATFORM} MATCHES "Darwin-arm64")
    set(suffix macosArm64)
    set(FC "gfortran")
    set(FEXTRALIB "-lgfortran")
    set(NO_AVX512 1)
    set(DYNAMIC_ARCH 1)
    string(APPEND OPENBLAS_CFLAGS " -mno-outline-atomics")
# linuxArm64: uncomment when needed
# elseif(${TARGET_OS} STREQUAL "linuxArm64")
#     set(suffix linuxArm64)
#     set(FC "gfortran")
#     set(FEXTRALIB "-lgfortran")
#     set(NO_AVX512 1)
#     set(DYNAMIC_ARCH 1)
elseif (${TARGET_OS} MATCHES "mingwX64")
    set(suffix mingwX64)
    set(FC "gfortran -m64")
    set(NO_AVX512 1)
    set(DYNAMIC_ARCH 1)
else()
    message(WARNING "Platform ${PLATFORM} is not supported")
    return()
endif ()
########################

#### DOWNLOAD AND INSTALL OPENBLAS ####
include(ExternalProject)
if (${TARGET_OS} STREQUAL "mingwX64")
    ExternalProject_Add(openblas
            URL                 ${URL_OPENBLAS}
            PREFIX              ${CMAKE_CURRENT_BINARY_DIR}/openblas
            SOURCE_DIR          ${CMAKE_CURRENT_BINARY_DIR}/openblas-install
            CONFIGURE_COMMAND   ""
            BUILD_COMMAND       ""
            INSTALL_COMMAND     ""
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
    #### INCLUDE OPENBLAS ####
    ExternalProject_Get_property(openblas SOURCE_DIR)
    set(OPENBLAS_INSTALL_DIR ${SOURCE_DIR})
    ########################
else ()
    find_program(MAKE_EXE NAMES make mingw32-make)
    if (NOT MAKE_EXE)
        message(FATAL_ERROR "Could not find 'make' executable (tried: make, mingw32-make). Please install it and ensure it is in your PATH.")
    endif ()

    set(OPENBLAS_BUILD_ARGS
            -C <SOURCE_DIR> -s
            CC=${CC}
            HOSTCC=${HOSTCC}
            BINARY=${BINARY}
            USE_OPENMP=${USE_OPENMP}
            NO_AVX512=${NO_AVX512}
            DYNAMIC_ARCH=${DYNAMIC_ARCH}
            DYNAMIC_LIST=${DYNAMIC_LIST}
            NUM_THREADS=${NUM_THREADS}
            "CFLAGS=${OPENBLAS_CFLAGS}"
    )
    if(TARGET_CPU)
        list(APPEND OPENBLAS_BUILD_ARGS TARGET=${TARGET_CPU})
    endif()
    if(ARM_SOFTFP_ABI)
        list(APPEND OPENBLAS_BUILD_ARGS ARM_SOFTFP_ABI=1)
    endif()
    if(RANLIB)
        list(APPEND OPENBLAS_BUILD_ARGS RANLIB=${RANLIB})
    endif()
    if(AR)
        list(APPEND OPENBLAS_BUILD_ARGS AR=${AR})
    endif()
    if(NOFORTRAN)
        list(APPEND OPENBLAS_BUILD_ARGS NOFORTRAN=1)
    else()
        list(APPEND OPENBLAS_BUILD_ARGS
                FC=${FC}
                F_COMPILER=${F_COMPILER}
                FEXTRALIB=${FEXTRALIB}
        )
    endif()

    include(ProcessorCount)
    ProcessorCount(NPROC)
    if(NOT NPROC OR NPROC EQUAL 0)
        set(NPROC 1)
    endif()

    ExternalProject_Add(openblas
            URL                 ${URL_OPENBLAS}
            PREFIX              ${CMAKE_CURRENT_BINARY_DIR}/openblas
            INSTALL_DIR         ${CMAKE_CURRENT_BINARY_DIR}/openblas-install
            CONFIGURE_COMMAND   ""
            BUILD_COMMAND       ${MAKE_EXE} -j${NPROC} ${OPENBLAS_BUILD_ARGS}
            INSTALL_COMMAND     ${MAKE_EXE} -C <SOURCE_DIR> install PREFIX=<INSTALL_DIR> CC=${CC}
            DOWNLOAD_EXTRACT_TIMESTAMP TRUE
            )
    #### INCLUDE OPENBLAS ####
    ExternalProject_Get_property(openblas INSTALL_DIR)
    set(OPENBLAS_INSTALL_DIR ${INSTALL_DIR})
endif()

include_directories(${OPENBLAS_INSTALL_DIR}/include)
set(STATIC_OPENBLAS ${OPENBLAS_INSTALL_DIR}/lib/libopenblas.a)
########################

#### VARS ####
include_directories("src/main/headers")
set(SRC_FILES_FOR_SHARED
        src/main/cpp/jni_Linalg.cpp
        src/main/cpp/jni_JniMath.cpp
        src/main/cpp/JniStat.cpp
        src/main/cpp/ComplexDouble.cpp
        src/main/cpp/mk_math.cpp
        src/main/cpp/mk_linalg.cpp
        src/main/cpp/mk_stat.cpp
        )
set(SRC_FILES_FOR_STATIC
        src/main/cpp/mk_math.cpp
        src/main/cpp/mk_linalg.cpp
        src/main/cpp/mk_stat.cpp)
########################

### TARGETS
if (${TARGET_OS} STREQUAL "mingwX64")
    set(LIB_GCC "-static-libgcc -static-libstdc++ -static -lpthread")
elseif(TARGET_OS IN_LIST ANDROID_TARGETS)
    # libc++ is linked statically: nothing ships libc++_shared.so next to the library.
    # 16 KB ELF alignment: devices with 16 KB pages refuse to load 4 KB-aligned libraries.
    set(LIB_GCC "-ldl -lm -static-libstdc++ -Wl,-z,max-page-size=16384 -Wl,--no-undefined")
elseif(${CMAKE_SYSTEM_NAME} STREQUAL "Linux")
    set(LIB_GCC "-static-libgcc -Wl,--no-undefined")
else()
    set(LIB_GCC "-static-libgcc")
endif()

########################

#### Find JNI files ####
if (NOT TARGET_OS IN_LIST ANDROID_TARGETS)
    find_package(JNI REQUIRED)
endif ()
########################

#### BUILD SHARED LIBRARY ####
# Kotlin/Native links this archive next to libopenblas.a, see the host cinterop in build.gradle.kts.
add_library(multik_gfortran_runtime STATIC src/main/cpp/gfortran_runtime.cpp)
set_target_properties(multik_gfortran_runtime PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(LIB_NAME multik_jni-${suffix})

add_library(${LIB_NAME} SHARED ${SRC_FILES_FOR_SHARED})
target_compile_features(${LIB_NAME} PRIVATE cxx_std_14)
target_compile_options(${LIB_NAME} PRIVATE
                                        -fPIC
                                        -O3
                                        -fno-exceptions
                                        -fno-math-errno
                                        -freciprocal-math
                                        -flto
                                        -funroll-loops
)
target_include_directories(${LIB_NAME} PUBLIC ${JNI_INCLUDE_DIRS})
target_link_libraries(${LIB_NAME} optimized
        ${STATIC_OPENBLAS}
        multik_gfortran_runtime
        ${LIB_GCC}
)
add_dependencies(${LIB_NAME} openblas)
