include(FetchContent)
option(COGITAR_TEST_TIMINGS "Include local timing reports in CTest" ON)
FetchContent_Declare(doctest
    URL https://codeload.github.com/doctest/doctest/tar.gz/refs/tags/v2.5.3
    URL_HASH SHA256=174ebc4e769928959614789c5b4e9c3d0a0f81a62bb608756b127bfebfb21331
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    SOURCE_SUBDIR cogitar-header-only)
FetchContent_MakeAvailable(doctest)

add_executable(cogitar_unit
    support/test_main.cpp
    unit/base/test_base.cpp
    unit/math/test_vec.cpp unit/math/test_vec3d_cross.cpp unit/math/test_quat.cpp
    unit/math/test_matrix.cpp unit/math/test_matrix_inverse.cpp unit/math/test_matrix_dispatch.cpp unit/math/test_world_position.cpp unit/math/test_world_rebasing.cpp
    unit/math/test_ulp.cpp unit/math/test_golden.cpp unit/math/fp_contraction_witness.cpp
    unit/math/test_f64_types.cpp unit/math/test_f64_replay.cpp unit/math/test_sin_pair.cpp
    unit/math/test_veci.cpp
    unit/math/test_f64_matrix_conventions.cpp
    unit/math/test_mat3.cpp unit/math/test_rot2.cpp
    unit/math/test_euler.cpp
    unit/math/test_inverse_trigonometric.cpp
    unit/math/test_fp_determinism.cpp unit/math/fp_oracle.cpp
    unit/math/test_geometry.cpp unit/math/test_geometry_reference.cpp unit/math/test_bvh.cpp
    unit/math/test_obb.cpp
    unit/math/test_convex_clip.cpp
    unit/math/test_convex_hull.cpp unit/math/test_convex_hull_digests.cpp
    unit/math/test_triangulation.cpp
    unit/math/test_tan.cpp unit/math/test_projection.cpp unit/math/test_camera_projections.cpp
    unit/math/test_pow.cpp unit/math/test_fast_f32.cpp unit/math/test_fast_f64.cpp
    unit/math/test_transform.cpp unit/math/test_issue_regressions.cpp)
target_sources(cogitar_unit PRIVATE unit/math/test_batch.cpp unit/math/test_transform_batch.cpp
    unit/math/test_culling.cpp unit/math/test_scalar_fma.cpp)
target_include_directories(cogitar_unit PRIVATE support "${PROJECT_SOURCE_DIR}/src/math")
target_include_directories(cogitar_unit SYSTEM PRIVATE "${doctest_SOURCE_DIR}")
target_link_libraries(cogitar_unit PRIVATE cogitar::cogitar)
if(NOT COGITAR_TEST_TIMINGS)
    target_compile_definitions(cogitar_unit PRIVATE COGITAR_NO_TEST_TIMINGS)
endif()
target_compile_options(cogitar_unit PRIVATE "${cogitar_no_vector}" "${cogitar_warnings}")
if(WIN32)
    target_compile_definitions(cogitar_unit PRIVATE _CRT_SECURE_NO_WARNINGS)
    target_sources(cogitar_unit PRIVATE unit/math/fp_windows_fma.cpp)
endif()
if(cogitar_native_msvc)
    target_sources(cogitar_unit PRIVATE unit/math/fp_msvc_isa.c)
    set_property(SOURCE unit/math/fp_msvc_isa.c APPEND PROPERTY COMPILE_OPTIONS /arch:AVX2)
    set_target_properties(cogitar_unit PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES)
endif()
add_test(NAME cogitar_unit COMMAND cogitar_unit)

add_executable(cogitar_hull_no_heap unit/math/test_convex_hull_no_heap.cpp)
target_link_libraries(cogitar_hull_no_heap PRIVATE cogitar::cogitar)
target_compile_options(cogitar_hull_no_heap PRIVATE "${cogitar_warnings}")
add_test(NAME convex_hull_into_allocates_nothing COMMAND cogitar_hull_no_heap)
if(COGITAR_SANITIZE_FLOAT_CAST)
    add_test(NAME cogitar_bvh_float_cast
        COMMAND cogitar_unit --test-case=bvh_bulk_build_handles_centres_closer_than_the_f32_normal_range)
endif()
if(UNIX)
    target_sources(cogitar_unit PRIVATE
        unit/math/atan2_rounding_witness.c unit/math/test_atan2_failure.cpp)
endif()
if(cogitar_x86 AND NOT cogitar_native_msvc)
    # test_pow.cpp runs the 4- and 8-lane pow kernel under the SSE2 ABI to prove it widens. The wide
    # vectors never cross this file's boundary, so clang's ABI-change warning names no real hazard.
    set_property(SOURCE unit/math/test_pow.cpp APPEND PROPERTY COMPILE_OPTIONS
        "${cogitar_clang}-Wno-psabi")
endif()

if(cogitar_x86 AND COGITAR_X86_LEVEL GREATER 1)
    add_executable(cogitar_baseline_check_probe support/baseline_check_probe.cpp)
    target_link_libraries(cogitar_baseline_check_probe PRIVATE cogitar::cogitar)
    add_test(NAME cogitar_baseline_check_probe COMMAND cogitar_baseline_check_probe)
endif()

add_executable(cogitar_tier_probe support/tier_probe.cpp)
target_link_libraries(cogitar_tier_probe PRIVATE cogitar::cogitar)
set(cogitar_forced_tiers scalar)
if(cogitar_x86)
    list(APPEND cogitar_forced_tiers sse42 avx2 avx512)
else()
    list(APPEND cogitar_forced_tiers neon)
endif()
if(CMAKE_HOST_WIN32)
    # Native CTest cannot execute a shebang; use Git Bash rather than the WSL launcher.
    find_program(cogitar_bash bash HINTS "$ENV{ProgramFiles}/Git/bin" REQUIRED)
endif()
foreach(tier IN LISTS cogitar_forced_tiers)
    add_test(
        NAME cogitar_unit_tier_${tier}
        COMMAND ${cogitar_bash} "${PROJECT_SOURCE_DIR}/scripts/run_unit_forced_tier.sh"
                ${tier}
                $<TARGET_FILE:cogitar_tier_probe>
                $<TARGET_FILE:cogitar_unit>)
    add_test(NAME cogitar_hull_no_heap_tier_${tier}
        COMMAND ${cogitar_bash} "${PROJECT_SOURCE_DIR}/scripts/run_unit_forced_tier.sh"
                ${tier} $<TARGET_FILE:cogitar_tier_probe> $<TARGET_FILE:cogitar_hull_no_heap>)
    set_tests_properties(cogitar_hull_no_heap_tier_${tier} cogitar_unit_tier_${tier} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

add_executable(cogitar_perf_inverse_trig EXCLUDE_FROM_ALL unit/math/perf_inverse_trigonometric.cpp)
target_link_libraries(cogitar_perf_inverse_trig PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_inverse_trig PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_scalar EXCLUDE_FROM_ALL unit/math/perf_scalar.cpp)
target_link_libraries(cogitar_perf_scalar PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_scalar PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_slerp EXCLUDE_FROM_ALL unit/math/perf_slerp.cpp)
target_link_libraries(cogitar_perf_slerp PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_slerp PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_batch EXCLUDE_FROM_ALL unit/math/perf_batch.cpp)
target_include_directories(cogitar_perf_batch PRIVATE support "${PROJECT_SOURCE_DIR}/src/math")
target_link_libraries(cogitar_perf_batch PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_batch PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_fast_f32 EXCLUDE_FROM_ALL unit/math/perf_fast_f32.cpp)
target_link_libraries(cogitar_perf_fast_f32 PRIVATE cogitar::cogitar)

# Inherit link dependencies but not Cogitar's FP options, like a manual consumer build.
function(cogitar_fast_f32_consumer mode)
    set(target cogitar_fast_f32_consumer_${mode})
    add_executable(${target} unit/math/test_fast_f32_consumer.cpp)
    target_link_libraries(${target} PRIVATE "$<LINK_ONLY:cogitar::cogitar>")
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_definitions(${target} PRIVATE "$<TARGET_PROPERTY:cogitar,INTERFACE_COMPILE_DEFINITIONS>")
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_compile_options(${target} PRIVATE ${ARGN})
    if(cogitar_x86 AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
       AND NOT WIN32 AND NOT CMAKE_CROSSCOMPILING)
        # A baseline x86-64 build could pass simply because the target has no FMA.
        target_compile_options(${target} PRIVATE -march=native)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES ENVIRONMENT "COGITAR_FORCE_TIER=scalar")
endfunction()

if(cogitar_native_msvc)
    # Debug /RTC checks cannot be combined with /O2.
    cogitar_fast_f32_consumer(on /fp:precise /fp:contract)
else()
    foreach(mode IN ITEMS fast on)
        cogitar_fast_f32_consumer(${mode} "${cogitar_clang}-O2" "${cogitar_clang}-ffp-contract=${mode}")
    endforeach()
endif()

# The call-free f32 and f64 kernels inlined into array loops, plain and with a clamped input,
# against the library spans; the f32 consumer above only calls them through function pointers.
set(cogitar_loop_functions
    cogitar_loop_asin_f32 cogitar_loop_acos_f32 cogitar_loop_atan_f32 cogitar_loop_log_f32
    cogitar_clamp_asin_f32 cogitar_clamp_acos_f32 cogitar_clamp_atan_f32 cogitar_clamp_log_f32
    cogitar_loop_asin_f64 cogitar_loop_acos_f64 cogitar_loop_atan_f64
    cogitar_clamp_asin_f64 cogitar_clamp_acos_f64 cogitar_clamp_atan_f64)
list(JOIN cogitar_loop_functions "," cogitar_loop_function_list)
function(cogitar_fast_loop_consumer mode)
    set(target cogitar_fast_loop_consumer_${mode})
    add_executable(${target} unit/math/test_fast_loop_consumer.cpp)
    target_link_libraries(${target} PRIVATE "$<LINK_ONLY:cogitar::cogitar>")
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_definitions(${target} PRIVATE "$<TARGET_PROPERTY:cogitar,INTERFACE_COMPILE_DEFINITIONS>")
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_compile_options(${target} PRIVATE ${ARGN})
    set(native FALSE)
    if(cogitar_x86 AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"
       AND NOT WIN32 AND NOT CMAKE_CROSSCOMPILING)
        # FMA hardware, so a lost contraction barrier would change bits.
        target_compile_options(${target} PRIVATE -march=native)
        set(native TRUE)
    endif()
    add_test(NAME ${target} COMMAND ${target})
    set_tests_properties(${target} PROPERTIES ENVIRONMENT "COGITAR_FORCE_TIER=scalar")
    # Vectorisation is promised for Clang, whose barrier is chosen to keep it.
    if(native AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_OBJDUMP)
        add_test(NAME ${target}_vectorised
                 COMMAND "${CMAKE_COMMAND}" "-DOBJDUMP=${CMAKE_OBJDUMP}"
                         "-DOBJECT=$<TARGET_OBJECTS:${target}>"
                         "-DFUNCTIONS=${cogitar_loop_function_list}"
                         -P "${CMAKE_CURRENT_SOURCE_DIR}/check_vectorised.cmake")
    endif()
endfunction()

if(cogitar_native_msvc)
    cogitar_fast_loop_consumer(on /fp:precise /fp:contract)
else()
    foreach(mode IN ITEMS fast on)
        cogitar_fast_loop_consumer(${mode} "${cogitar_clang}-O2" "${cogitar_clang}-ffp-contract=${mode}")
    endforeach()
endif()

# The library's interface flags are left out so the consumer contracts whatever it can reach.
function(cogitar_matrix_consumer)
    add_executable(cogitar_matrix_consumer unit/math/test_matrix_consumer.cpp)
    target_link_libraries(cogitar_matrix_consumer PRIVATE "$<LINK_ONLY:cogitar::cogitar>")
    target_include_directories(cogitar_matrix_consumer PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_definitions(cogitar_matrix_consumer PRIVATE
        "$<TARGET_PROPERTY:cogitar,INTERFACE_COMPILE_DEFINITIONS>")
    target_compile_features(cogitar_matrix_consumer PRIVATE cxx_std_23)
    target_compile_options(cogitar_matrix_consumer PRIVATE ${ARGN})
    add_test(NAME cogitar_matrix_consumer COMMAND cogitar_matrix_consumer)
endfunction()

if(cogitar_native_msvc)
    cogitar_matrix_consumer(/fp:precise /fp:contract /arch:AVX2)
elseif(cogitar_x86)
    cogitar_matrix_consumer("${cogitar_clang}-O2" "${cogitar_clang}-ffp-contract=fast"
        "${cogitar_clang}-mfma")
else()
    cogitar_matrix_consumer("${cogitar_clang}-O2" "${cogitar_clang}-ffp-contract=fast")
endif()

if(cogitar_x86)
    add_executable(cogitar_v3_consumer unit/math/test_v3_consumer.cpp)
    target_link_libraries(cogitar_v3_consumer PRIVATE cogitar::cogitar)
    if(cogitar_native_msvc)
        target_compile_options(cogitar_v3_consumer PRIVATE /arch:AVX2)
    else()
        target_compile_options(cogitar_v3_consumer PRIVATE "${cogitar_clang}-march=x86-64-v3")
    endif()
    add_test(NAME cogitar_v3_consumer
        COMMAND ${cogitar_bash} "${PROJECT_SOURCE_DIR}/scripts/run_unit_forced_tier.sh"
                avx2 $<TARGET_FILE:cogitar_tier_probe> $<TARGET_FILE:cogitar_v3_consumer>)
    set_tests_properties(cogitar_v3_consumer PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set(target cogitar_fast_f64_contraction)
    add_executable(${target} unit/math/test_fast_f64_contraction.cpp unit/math/fast_f64_unfused.c)
    target_link_libraries(${target} PRIVATE "$<LINK_ONLY:cogitar::cogitar>")
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/include")
    target_compile_definitions(${target} PRIVATE "$<TARGET_PROPERTY:cogitar,INTERFACE_COMPILE_DEFINITIONS>")
    target_compile_features(${target} PRIVATE cxx_std_23)
    target_compile_options(${target} PRIVATE -O2
        "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=fast>"
        "$<$<COMPILE_LANGUAGE:C>:-ffp-contract=off>")
    if(cogitar_x86)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-mfma>")
        add_test(NAME ${target} COMMAND ${cogitar_bash} "${PROJECT_SOURCE_DIR}/scripts/run_unit_forced_tier.sh"
                 avx2 $<TARGET_FILE:cogitar_tier_probe> $<TARGET_FILE:${target}>)
    else()
        add_test(NAME ${target} COMMAND ${target})
    endif()
    set_tests_properties(${target} PROPERTIES SKIP_RETURN_CODE 77)
endif()

add_executable(cogitar_perf_fast_f64 EXCLUDE_FROM_ALL unit/math/perf_fast_f64.cpp)
target_link_libraries(cogitar_perf_fast_f64 PRIVATE cogitar::cogitar)

find_package(Threads REQUIRED)
add_executable(cogitar_sweep_fast_f32 EXCLUDE_FROM_ALL unit/math/sweep_fast_f32.cpp)
target_link_libraries(cogitar_sweep_fast_f32 PRIVATE cogitar::cogitar Threads::Threads)

add_executable(cogitar_sweep_fast_f64 EXCLUDE_FROM_ALL unit/math/sweep_fast_f64.cpp)
target_link_libraries(cogitar_sweep_fast_f64 PRIVATE cogitar::cogitar Threads::Threads)

add_executable(cogitar_sweep_inline_vs_fallback EXCLUDE_FROM_ALL
    unit/math/sweep_inline_vs_fallback.cpp)
target_link_libraries(cogitar_sweep_inline_vs_fallback PRIVATE cogitar::cogitar Threads::Threads)
if(cogitar_x86 AND NOT cogitar_native_msvc)
    target_compile_options(cogitar_sweep_inline_vs_fallback PRIVATE "${cogitar_clang}-march=x86-64-v3")
elseif(cogitar_native_msvc)
    target_compile_options(cogitar_sweep_inline_vs_fallback PRIVATE /arch:AVX2)
endif()

foreach(target IN ITEMS cogitar_unit cogitar_tier_probe cogitar_sweep_fast_f32 cogitar_sweep_fast_f64)
    target_include_directories(${target} PRIVATE "${PROJECT_SOURCE_DIR}/src")
endforeach()

add_executable(cogitar_perf_transform_batch EXCLUDE_FROM_ALL unit/math/perf_transform_batch.cpp)
target_include_directories(cogitar_perf_transform_batch PRIVATE "${PROJECT_SOURCE_DIR}/src/math")
target_link_libraries(cogitar_perf_transform_batch PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_transform_batch PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_culling EXCLUDE_FROM_ALL unit/math/perf_culling.cpp)
target_include_directories(cogitar_perf_culling PRIVATE "${PROJECT_SOURCE_DIR}/src/math")
target_link_libraries(cogitar_perf_culling PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_culling PRIVATE "${cogitar_no_vector}")

add_executable(cogitar_perf_matrix_inverse EXCLUDE_FROM_ALL unit/math/perf_matrix_inverse.cpp)
target_include_directories(cogitar_perf_matrix_inverse PRIVATE "${PROJECT_SOURCE_DIR}/src/math")
target_link_libraries(cogitar_perf_matrix_inverse PRIVATE cogitar::cogitar)
target_compile_options(cogitar_perf_matrix_inverse PRIVATE "${cogitar_no_vector}")

if(COGITAR_TEST_TIMINGS)
    add_executable(cogitar_perf_pow unit/math/perf_pow.cpp)
    target_link_libraries(cogitar_perf_pow PRIVATE cogitar::cogitar)
    add_test(NAME cogitar_perf_pow COMMAND cogitar_perf_pow)

    add_executable(cogitar_perf_world_rebasing unit/math/perf_world_rebasing.cpp)
    target_link_libraries(cogitar_perf_world_rebasing PRIVATE cogitar::cogitar)
    add_test(NAME cogitar_perf_world_rebasing COMMAND cogitar_perf_world_rebasing)
endif()

add_executable(cogitar_perf_matrix_dispatch EXCLUDE_FROM_ALL
    unit/math/perf_matrix_dispatch.cpp unit/math/perf_matrix_dispatch_rows.cpp)
target_link_libraries(cogitar_perf_matrix_dispatch PRIVATE cogitar::cogitar)

add_executable(cogitar_perf_geometry EXCLUDE_FROM_ALL unit/math/perf_geometry.cpp)
target_link_libraries(cogitar_perf_geometry PRIVATE cogitar::cogitar)

add_executable(cogitar_perf_bvh EXCLUDE_FROM_ALL unit/math/perf_bvh.cpp)
target_link_libraries(cogitar_perf_bvh PRIVATE cogitar::cogitar)

add_executable(cogitar_perf_convex_hull EXCLUDE_FROM_ALL unit/math/perf_convex_hull.cpp)
target_include_directories(cogitar_perf_convex_hull PRIVATE "${PROJECT_SOURCE_DIR}/src/math")
target_link_libraries(cogitar_perf_convex_hull PRIVATE cogitar::cogitar)

add_executable(cogitar_perf_triangulation EXCLUDE_FROM_ALL unit/math/perf_triangulation.cpp)
target_link_libraries(cogitar_perf_triangulation PRIVATE cogitar::cogitar)

add_executable(cogitar_package_smoke standalone_math/consumer.cpp)
target_link_libraries(cogitar_package_smoke PRIVATE cogitar::cogitar)
add_test(NAME cogitar_package_smoke COMMAND cogitar_package_smoke)

add_executable(cogitar_base_smoke standalone_base/consumer.cpp)
target_link_libraries(cogitar_base_smoke PRIVATE cogitar::base)
add_test(NAME cogitar_base_smoke COMMAND cogitar_base_smoke)

configure_file(installed_consumer.cmake.in installed_consumer.cmake @ONLY)
foreach(layer IN ITEMS base math)
    add_test(NAME cogitar_installed_${layer}
        COMMAND "${CMAKE_COMMAND}" "-Dlayer=${layer}" "-Dconfig=$<CONFIG>"
                "-Dmath_archive=$<TARGET_FILE_NAME:cogitar>"
                -P "${CMAKE_CURRENT_BINARY_DIR}/installed_consumer.cmake")
endforeach()
