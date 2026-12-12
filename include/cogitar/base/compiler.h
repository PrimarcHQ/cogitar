#pragma once

#ifdef __cplusplus
#include <bit>
#define HX_BIT_CAST(type, ...) std::bit_cast<type>(__VA_ARGS__)
#endif

#if defined(__clang__) || defined(__GNUC__)
#if defined(__clang__)
#define HX_COMPILER_CLANG
#else
#define HX_COMPILER_GCC
#endif
#define HX_EXPECT(value, expected) __builtin_expect((value), (expected))
#define HX_NOINLINE __attribute__((noinline))
#define HX_COLD __attribute__((cold))
#define HX_FORCE_INLINE inline __attribute__((always_inline))
#define HX_TARGET(isa) __attribute__((target(isa)))
#define HX_CONSTRUCTOR(priority) __attribute__((constructor(priority)))
#define HX_FENV_ACCESS() _Pragma("STDC FENV_ACCESS ON")
#define HX_TRAP() __builtin_trap()
#if defined(HX_COMPILER_CLANG)
#define HX_BREAKPOINT() __builtin_debugtrap()
#else
#define HX_BREAKPOINT() HX_TRAP()
#endif
#elif defined(_MSC_VER)
#include <intrin.h>
#define HX_COMPILER_MSVC
#define HX_EXPECT(value, expected) (value)
#define HX_NOINLINE __declspec(noinline)
#define HX_COLD
#define HX_FORCE_INLINE __forceinline
#define HX_TARGET(isa)
#define HX_FENV_ACCESS() __pragma(fenv_access(on))
#define HX_TRAP() __ud2()
#define HX_BREAKPOINT() __debugbreak()
#else
#error "Unsupported compiler."
#endif

#ifndef __cplusplus
#include <stdint.h>

static inline unsigned hx_clz32(uint32_t x) {
#if defined(HX_COMPILER_MSVC)
    unsigned long index;
    return _BitScanReverse(&index, x) ? 31u - index : 32u;
#else
    return x ? (unsigned)__builtin_clz(x) : 32u;
#endif
}
#endif
