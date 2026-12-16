cmake_minimum_required(VERSION 3.25)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR AND NOT CMAKE_TOOLCHAIN_FILE AND NOT CMAKE_HOST_WIN32)
    if(NOT DEFINED CMAKE_C_COMPILER AND "$ENV{CC}" STREQUAL "")
        find_program(CMAKE_C_COMPILER NAMES clang REQUIRED)
    endif()
    if(NOT DEFINED CMAKE_CXX_COMPILER AND "$ENV{CXX}" STREQUAL "")
        find_program(CMAKE_CXX_COMPILER NAMES clang++ REQUIRED)
    endif()
endif()
project(cogitar VERSION 1.5.1 LANGUAGES C CXX)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(COGITAR_BUILD_TESTS "Build Cogitar tests" ${PROJECT_IS_TOP_LEVEL})
option(COGITAR_BUILD_EXAMPLES "Build Cogitar examples" ${PROJECT_IS_TOP_LEVEL})
option(COGITAR_SANITIZE "Enable AddressSanitizer and UBSan" OFF)
option(COGITAR_SANITIZE_FLOAT_CAST "Check for out-of-range float-to-integer casts" OFF)
option(COGITAR_SCALAR_ONLY "Build without SIMD matrix kernels" OFF)
set(COGITAR_X86_LEVEL 1 CACHE STRING "Lowest x86-64 level (1 or 3) the x64 library may assume")
set_property(CACHE COGITAR_X86_LEVEL PROPERTY STRINGS 1 3)
if(NOT COGITAR_X86_LEVEL MATCHES "^[13]$")
    message(FATAL_ERROR "COGITAR_X86_LEVEL must be 1 or 3.")
endif()

if(WIN32)
    if(CMAKE_C_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        set(cogitar_native_msvc TRUE)
    elseif(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND
           CMAKE_C_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC" AND
           CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        set(cogitar_clang /clang:)
    else()
        message(FATAL_ERROR "Use MSVC or clang-cl on Windows.")
    endif()
elseif(NOT CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$" OR
       NOT CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
    message(FATAL_ERROR "Use Clang or GCC on Unix.")
endif()

if(COGITAR_SANITIZE)
    # clang-cl takes GCC-style flags only through /clang:, and its ASan runtimes link differently,
    # so only the GCC-style Unix drivers are sanitized.
    if(WIN32)
        message(WARNING "COGITAR_SANITIZE is ignored for MSVC and clang-cl.")
    elseif(CMAKE_C_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$" AND
           CMAKE_CXX_COMPILER_ID MATCHES "^(AppleClang|Clang|GNU)$")
        set(cogitar_sanitize_runtime -fsanitize=address,undefined)
        set(cogitar_sanitize_compile ${cogitar_sanitize_runtime} -fno-omit-frame-pointer)
    endif()
endif()
if(COGITAR_SANITIZE_FLOAT_CAST)
    if(cogitar_native_msvc)
        message(FATAL_ERROR "COGITAR_SANITIZE_FLOAT_CAST requires Clang or GCC.")
    endif()
    list(APPEND cogitar_sanitize_runtime -fsanitize=float-cast-overflow)
    list(APPEND cogitar_sanitize_compile -fno-sanitize-recover=float-cast-overflow)
endif()

set(cogitar_arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(cogitar_arch "${CMAKE_OSX_ARCHITECTURES}")
endif()
if(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin|Windows)$" AND cogitar_arch MATCHES "^(x86_64|AMD64|amd64)$"
   AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(cogitar_x86 TRUE)
    set(cogitar_base_sources src/base/cpu/x86.cpp src/base/cpu/x86_detect.cpp)
elseif(CMAKE_SYSTEM_NAME MATCHES "^(Linux|Darwin)$" AND cogitar_arch MATCHES "^(arm64|aarch64)$"
       AND CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(cogitar_base_sources src/base/cpu/arm64.cpp)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
       AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15)
        enable_language(ASM)
        list(APPEND cogitar_base_sources src/base/cpu/arm64_gcc.S)
        if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS 14)
            set_source_files_properties(src/base/cpu/arm64_gcc.S PROPERTIES
                COMPILE_DEFINITIONS COGITAR_NEEDS_COUNTER_READS)
        endif()
    endif()
else()
    message(FATAL_ERROR "Supported targets: Linux or macOS x64 or arm64, Windows x64 (one architecture per build).")
endif()

if(WIN32)
    # MSVC /fp:precise disables contraction unless /fp:contract is also set.
    if(cogitar_native_msvc)
        set(cogitar_fp /fp:precise /DHX_FP_CONTRACT_OFF)
    else()
        set(cogitar_fp /clang:-fno-fast-math /clang:-ffp-contract=off /DHX_FP_CONTRACT_OFF)
    endif()
    set(cogitar_consumer_fp
        "$<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/fp:precise;/DHX_FP_CONTRACT_OFF>"
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang>:/clang:-fno-fast-math;/clang:-ffp-contract=off;/DHX_FP_CONTRACT_OFF>")
else()
    set(cogitar_fp -fno-fast-math -ffp-contract=off -DHX_FP_CONTRACT_OFF)
    set(cogitar_consumer_fp "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:${cogitar_fp}>")
endif()
if(NOT cogitar_native_msvc)
    set(cogitar_no_vector
        "$<$<COMPILE_LANG_AND_ID:C,Clang,AppleClang>:${cogitar_clang}-fno-vectorize;${cogitar_clang}-fno-slp-vectorize>"
        "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang>:${cogitar_clang}-fno-vectorize;${cogitar_clang}-fno-slp-vectorize>"
        "$<$<COMPILE_LANG_AND_ID:C,GNU>:-fno-tree-vectorize>"
        "$<$<COMPILE_LANG_AND_ID:CXX,GNU>:-fno-tree-vectorize>")
endif()
set(cogitar_core_math_sources
    src/math/vendor/core-math/f32/sinf.c src/math/vendor/core-math/f32/cosf.c
    src/math/vendor/core-math/f32/tanf.c src/math/vendor/core-math/f32/expf.c
    src/math/vendor/core-math/f32/logf.c
    src/math/vendor/core-math/f64/sin.c src/math/vendor/core-math/f64/cos.c
    src/math/vendor/core-math/f64/tan.c
    src/math/vendor/core-math/f32/asinf.c src/math/vendor/core-math/f32/acosf.c
    src/math/vendor/core-math/f32/atanf.c src/math/vendor/core-math/f32/atan2f.c
    src/math/vendor/core-math/f64/asin.c src/math/vendor/core-math/f64/acos.c
    src/math/vendor/core-math/f64/atan.c src/math/vendor/core-math/f64/atan2.c
    src/math/vendor/core-math/f32/powf.c src/math/vendor/core-math/f64/pow.c)
set(cogitar_vendor_sources ${cogitar_core_math_sources}
    src/math/vendor/arm-optimized-routines/exp.c src/math/vendor/arm-optimized-routines/exp_data.c
    src/math/vendor/arm-optimized-routines/log.c src/math/vendor/arm-optimized-routines/log_data.c)

if(WIN32)
    # The static UCRT can round these operations differently from a single fused operation.
    set_property(SOURCE ${cogitar_vendor_sources} APPEND PROPERTY COMPILE_OPTIONS
        "/FI${CMAKE_CURRENT_SOURCE_DIR}/src/math/vendor/fused_override.h")
    list(APPEND cogitar_vendor_sources src/math/vendor/musl/fma.c src/math/vendor/musl/fmaf.c)
endif()
# From level 3 only the FMA build of the CORE-MATH kernels exists; it is added further down.
if(cogitar_x86 AND COGITAR_X86_LEVEL EQUAL 3)
    list(REMOVE_ITEM cogitar_vendor_sources ${cogitar_core_math_sources})
endif()

add_library(hx_base STATIC ${cogitar_base_sources} src/base/assert.cpp src/base/cpu/tier.cpp)
add_library(cogitar::base ALIAS hx_base)
set_target_properties(hx_base PROPERTIES EXPORT_NAME base CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
add_library(cogitar STATIC
    src/math/convex_clip.cpp
    src/math/convex_hull.cpp src/math/convex_hull_builder.cpp src/math/convex_hull_merge.cpp
    src/math/bvh.cpp src/math/dispatch.cpp src/math/eigen.cpp src/math/geometry.cpp src/math/matrix.cpp src/math/quat.cpp
    src/math/obb.cpp
    src/math/quatd.cpp
    src/math/rot2.cpp
    src/math/euler.cpp
    src/math/inverse_trigonometric.cpp src/math/pow.cpp src/math/projection.cpp
    src/math/scalar_kernels.cpp src/math/transcendental.cpp src/math/triangulation.cpp src/math/world_position.cpp
    ${cogitar_vendor_sources})
add_library(cogitar::cogitar ALIAS cogitar)
set_target_properties(cogitar PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO
    CXX_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
target_link_libraries(cogitar PUBLIC cogitar::base)
target_include_directories(cogitar PRIVATE src)
target_include_directories(hx_base PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    PRIVATE src)
target_compile_features(hx_base PUBLIC cxx_std_23)
target_compile_definitions(hx_base PUBLIC HX_ASSERT_LEVEL=1)
# Lets the headers check that library code compiles their inline functions as consumers do.
target_compile_definitions(cogitar PRIVATE COGITAR_LIBRARY_SOURCE)
target_compile_definitions(hx_base PRIVATE COGITAR_LIBRARY_SOURCE)
if(COGITAR_SCALAR_ONLY)
    target_compile_definitions(hx_base PUBLIC HX_SIMD_FORCE_SCALAR)
endif()
target_compile_options(hx_base PRIVATE ${cogitar_fp} "${cogitar_no_vector}")
target_compile_options(cogitar PRIVATE ${cogitar_fp} "${cogitar_no_vector}")
target_compile_options(cogitar INTERFACE ${cogitar_consumer_fp})
# Public headers must stay clean for consumers who build with -Wdouble-promotion -Werror.
set(cogitar_warnings "$<$<COMPILE_LANG_AND_ID:CXX,Clang,AppleClang,GNU>:-Wdouble-promotion>")
target_compile_options(hx_base PRIVATE "${cogitar_warnings}")
target_compile_options(cogitar PRIVATE "${cogitar_warnings}")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(cogitar PRIVATE m)
endif()
if(cogitar_sanitize_runtime)
    # In-tree consumers must be instrumented too: at -O0 each TU emits its own weak copy of
    # inline std::vector members, and if the linker keeps an uninstrumented copy, its missing
    # container annotations show up as false container-overflow reports. Installed consumers
    # choose their own instrumentation, so the export keeps only the runtime link below.
    target_compile_options(hx_base PUBLIC "$<BUILD_INTERFACE:${cogitar_sanitize_compile}>")
    # libc++ annotates vectors under ASan by default; libstdc++ only with this define.
    target_compile_definitions(hx_base PUBLIC "$<BUILD_INTERFACE:_GLIBCXX_SANITIZE_VECTOR=1>")
    # A static archive does not link the runtimes needed by its instrumented objects.
    target_link_options(hx_base INTERFACE ${cogitar_sanitize_runtime})
endif()

if(cogitar_x86)
    target_compile_definitions(hx_base PUBLIC HX_X86_LEVEL=${COGITAR_X86_LEVEL})
    # The level only reaches the kernel objects: the library's own code, like its consumers, stays at
    # the baseline, so inline header functions compile the same everywhere.
    if(NOT cogitar_native_msvc)
        target_compile_options(cogitar PRIVATE "${cogitar_clang}-march=x86-64")
        target_compile_options(hx_base PRIVATE "${cogitar_clang}-march=x86-64")
        set_property(SOURCE src/base/cpu/x86_detect.cpp APPEND PROPERTY
            COMPILE_OPTIONS "${cogitar_clang}-mxsave")
    endif()
    # A program that calls only the kernels would otherwise leave out the object holding the
    # start-up check, and run their FMA and AVX instructions on any CPU.
    if(COGITAR_X86_LEVEL GREATER 1)
        if(WIN32)
            target_link_options(hx_base INTERFACE "LINKER:/INCLUDE:cogitar_x86_baseline_checked")
        elseif(APPLE)
            target_link_options(hx_base INTERFACE "LINKER:-u,_cogitar_x86_baseline_checked")
        else()
            target_link_options(hx_base INTERFACE "LINKER:-u,cogitar_x86_baseline_checked")
        endif()
    endif()
endif()
if(cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    foreach(level IN ITEMS 2 3 4)
        add_library(cogitar_x86_v${level} OBJECT src/math/matrix_x86.c)
        set_target_properties(cogitar_x86_v${level} PROPERTIES
            C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
        target_include_directories(cogitar_x86_v${level} PRIVATE include)
        target_compile_options(cogitar_x86_v${level} PRIVATE ${cogitar_fp})
        if(NOT cogitar_native_msvc)
            target_compile_options(cogitar_x86_v${level} PRIVATE "${cogitar_clang}-march=x86-64-v${level}")
        elseif(level EQUAL 3)
            target_compile_options(cogitar_x86_v${level} PRIVATE /arch:AVX2)
        elseif(level EQUAL 4)
            target_compile_options(cogitar_x86_v${level} PRIVATE /arch:AVX512)
        endif()
        target_compile_definitions(cogitar_x86_v${level} PRIVATE HX_TARGET_LEVEL=${level})
        target_sources(cogitar PRIVATE $<TARGET_OBJECTS:cogitar_x86_v${level}>)
    endforeach()
elseif(NOT cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    target_sources(cogitar PRIVATE src/math/matrix_neon.cpp)
endif()

# Below x86-64-v3 every fma in the vendored kernels is a library or software call. A second copy
# built for FMA hardware returns the same bits, and dispatch picks it once from the kernel tier. From
# level 3 that copy is the only one, called directly.
if(cogitar_x86 AND COGITAR_X86_LEVEL EQUAL 3)
    set(cogitar_fma_copy single)
elseif(cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    set(cogitar_fma_copy dispatched)
endif()
if(cogitar_fma_copy)
    add_library(cogitar_vendor_fma OBJECT ${cogitar_core_math_sources})
    set_target_properties(cogitar_vendor_fma PROPERTIES
        C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS NO POSITION_INDEPENDENT_CODE YES)
    target_include_directories(cogitar_vendor_fma PRIVATE include)
    target_compile_definitions(cogitar_vendor_fma PRIVATE
        HX_X86_LEVEL=${COGITAR_X86_LEVEL} COGITAR_HARDWARE_FMA_COPY)
    target_compile_options(cogitar_vendor_fma PRIVATE ${cogitar_fp} "${cogitar_no_vector}")
    set(cogitar_hardware_fma_header "${CMAKE_CURRENT_SOURCE_DIR}/src/math/vendor/hardware_fma.h")
    if(cogitar_native_msvc)
        target_compile_options(cogitar_vendor_fma PRIVATE /arch:AVX2 "/FI${cogitar_hardware_fma_header}")
    elseif(WIN32)
        target_compile_options(cogitar_vendor_fma PRIVATE
            "${cogitar_clang}-march=x86-64-v3" "/FI${cogitar_hardware_fma_header}")
    else()
        target_compile_options(cogitar_vendor_fma PRIVATE
            -march=x86-64-v3 "SHELL:-include ${cogitar_hardware_fma_header}")
    endif()
    if(cogitar_sanitize_runtime)
        target_compile_options(cogitar_vendor_fma PRIVATE ${cogitar_sanitize_runtime} -fno-omit-frame-pointer)
    endif()
    if(cogitar_fma_copy STREQUAL "dispatched")
        target_compile_definitions(cogitar_vendor_fma PRIVATE COGITAR_FMA_COPY_RENAME)
        target_compile_definitions(cogitar PRIVATE COGITAR_HARDWARE_FMA_DISPATCH)
    endif()
    target_sources(cogitar PRIVATE $<TARGET_OBJECTS:cogitar_vendor_fma>)
endif()

# Batch kernels follow the matrix pattern: one object per ISA level, plain C so MSVC builds them too.
target_sources(cogitar PRIVATE src/math/batch.cpp src/math/culling.cpp
    src/math/transform_batch.cpp src/math/skinning_batch.cpp)
if(cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    foreach(level IN ITEMS 2 3 4)
        target_sources(cogitar_x86_v${level} PRIVATE
            src/math/batch_x86.c src/math/transform_batch_simd.c)
    endforeach()
elseif(NOT cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    target_sources(cogitar PRIVATE src/math/batch_neon.c src/math/transform_batch_simd.c)
endif()

target_sources(cogitar PRIVATE
    src/math/fast_f32.cpp src/math/fast_f32_scalar.c
    src/math/fast_f64.cpp src/math/fast_f64_scalar.c)
if(cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    foreach(level IN ITEMS 2 3 4)
        target_sources(cogitar_x86_v${level} PRIVATE src/math/fast_f32_x86.c src/math/fast_f64_x86.c)
    endforeach()
elseif(NOT cogitar_x86 AND NOT COGITAR_SCALAR_ONLY)
    target_sources(cogitar PRIVATE src/math/fast_f32_neon.c src/math/fast_f64_neon.c)
endif()

if(COGITAR_BUILD_EXAMPLES)
    add_subdirectory(examples)
endif()
if(COGITAR_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

set(cogitar_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/cogitar")
configure_package_config_file(cmake/cogitarConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/cogitarConfig.cmake" INSTALL_DESTINATION "${cogitar_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/cogitarConfigVersion.cmake"
    COMPATIBILITY SameMajorVersion)
install(TARGETS hx_base EXPORT cogitarBaseTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT base)
install(DIRECTORY include/cogitar/base DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cogitar" COMPONENT base)
install(EXPORT cogitarBaseTargets NAMESPACE cogitar:: DESTINATION "${cogitar_package_dir}" COMPONENT base)
install(TARGETS cogitar EXPORT cogitarTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/cogitar/math DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/cogitar")
install(FILES LICENSE THIRD_PARTY_NOTICES.md DESTINATION "${CMAKE_INSTALL_DATADIR}/cogitar" COMPONENT base)
install(EXPORT cogitarTargets NAMESPACE cogitar:: DESTINATION "${cogitar_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/cogitarConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/cogitarConfigVersion.cmake" DESTINATION "${cogitar_package_dir}" COMPONENT base)
