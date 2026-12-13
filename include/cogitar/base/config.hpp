#pragma once

#include "cogitar/base/compiler.h"

// Keep contraction off so only explicit operations can fuse.
// Min and max keep the first operand for ties and unordered comparisons.

#if defined(_WIN32)
#define HX_PLATFORM_WINDOWS
#elif defined(__linux__) && !defined(__ANDROID__)
#define HX_PLATFORM_LINUX
#define HX_POSIX
#elif defined(__APPLE__)
#include <TargetConditionals.h>
#if defined(TARGET_OS_OSX) && TARGET_OS_OSX
#define HX_PLATFORM_MACOS
#define HX_POSIX
#else
#error "Cogitar does not support this Apple platform."
#endif
#else
#error "Cogitar builds for Linux, macOS and Windows."
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define HX_CPU_X86
#define HX_CPU_ARCH_BITS 64
#define HX_VECTOR_ALIGNMENT 16
#define HX_CACHE_LINE_BYTES 64
// Detection must run below the requested ISA level to reject older CPUs safely.
#if !defined(HX_X86_LEVEL) || HX_X86_LEVEL < 1 || HX_X86_LEVEL > 4
#error "HX_X86_LEVEL must be 1 to 4; link against cogitar::cogitar."
#endif
// Consumers compile these headers' inline functions at the baseline, so the library's own copies
// must match; only the separately built kernel objects may target a higher level.
#if defined(COGITAR_LIBRARY_SOURCE) && !defined(HX_TARGET_LEVEL) && \
    (defined(__SSE4_2__) || defined(__AVX__))
#error "Cogitar's own sources must build at the x86-64 baseline."
#endif
#if defined(HX_TARGET_LEVEL)
// Each copy must match the ISA level used by dispatch.
#if HX_TARGET_LEVEL == 2
#if defined(__AVX__) || defined(__AVX2__) || defined(__AVX512F__)
#error "A v2 copy must not enable AVX2 or AVX-512."
#endif
#elif HX_TARGET_LEVEL == 3
#if !defined(__AVX2__) || defined(__AVX512F__)
#error "A v3 copy must enable AVX2 without AVX-512."
#endif
#elif HX_TARGET_LEVEL == 4
#if !defined(__AVX512F__)
#error "A v4 copy must enable AVX-512."
#endif
#else
#error "Unknown x86 copy level."
#endif
#endif
// The scalar switch disables ISA-specific paths for reference builds.
#if !defined(HX_SIMD_FORCE_SCALAR) && (!defined(HX_TARGET_LEVEL) || defined(HX_SIMD_VALUE_COPY))
#if defined(__AVX512F__) && \
    ((defined(__AVX512VL__) && defined(__AVX512DQ__) && defined(__AVX512BW__)) || \
     (defined(HX_COMPILER_MSVC) && HX_TARGET_LEVEL == 4))
#define HX_USE_AVX512
#endif
#if defined(__AVX2__) || defined(HX_USE_AVX512)
#define HX_USE_AVX2
#endif
#if defined(__AVX__) || defined(HX_USE_AVX2)
#define HX_USE_AVX
#endif
#if defined(__SSE4_2__) || defined(HX_USE_AVX) || \
    (defined(HX_COMPILER_MSVC) && defined(HX_SIMD_VALUE_COPY) && HX_TARGET_LEVEL == 2)
#define HX_USE_SSE4_2
#endif
#if defined(__F16C__) || (defined(HX_COMPILER_MSVC) && defined(HX_USE_AVX2))
#define HX_USE_F16C
#endif
#if defined(__LZCNT__)
#define HX_USE_LZCNT
#endif
#if defined(__BMI__)
#define HX_USE_TZCNT
#endif
#if defined(__POPCNT__)
#define HX_USE_POPCNT
#endif
#if defined(__FMA__) && !defined(HX_DETERMINISTIC)
#define HX_USE_FMADD
#endif
#endif
#elif defined(__aarch64__)
#define HX_CPU_ARM
#define HX_CPU_ARCH_BITS 64
#define HX_VECTOR_ALIGNMENT 16
// Apple silicon needs 128-byte padding to avoid sharing cache lines.
#if defined(HX_PLATFORM_MACOS)
#define HX_CACHE_LINE_BYTES 128
#elif defined(HX_PLATFORM_LINUX)
// Match Linux arch/arm64/include/asm/cache.h (L1_CACHE_SHIFT = 6, read 2026-12-13).
#define HX_CACHE_LINE_BYTES 64
#else
#error "Unknown platform for ARM64."
#endif
#if defined(HX_TARGET_LEVEL) && HX_TARGET_LEVEL != 0
#error "Unknown ARM64 copy level."
#endif
#if !defined(HX_SIMD_FORCE_SCALAR) && !defined(HX_TARGET_LEVEL)
#define HX_USE_NEON
#if defined(__ARM_FEATURE_FMA) && !defined(HX_DETERMINISTIC)
#define HX_USE_FMADD
#endif
#endif
#else
#error "Cogitar builds for x86-64 and ARM64 only."
#endif

#if defined(HX_SIMD_VALUE_COPY) && HX_TARGET_LEVEL == 2
#define HX_SIMD_VALUE_NAMESPACE sse4_2_values
#elif defined(HX_SIMD_VALUE_COPY) && HX_TARGET_LEVEL == 3
#define HX_SIMD_VALUE_NAMESPACE avx2_values
#elif defined(HX_SIMD_VALUE_COPY) && HX_TARGET_LEVEL == 4
#define HX_SIMD_VALUE_NAMESPACE avx512_values
#elif defined(HX_SIMD_VALUE_COPY)
#error "Unknown x86 SIMD value copy."
#elif defined(HX_SIMD_FORCE_SCALAR)
#define HX_SIMD_VALUE_NAMESPACE scalar_values
#else
#define HX_SIMD_VALUE_NAMESPACE baseline_values
#endif

#if defined(__OPTIMIZE__)
#define HX_OPTIMISED
#endif
