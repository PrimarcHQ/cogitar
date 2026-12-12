#pragma once

#include "cogitar/base/compiler.h"
#include <math.h>
#include <stdint.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define core_math_expect(x, v) (x)
#define core_math_clzll(x) hx_pow_clz64((x))
#define core_math_ctz(x) hx_pow_ctz32((x))
#define core_math_ctzll(x) hx_pow_ctz64((x))
#define core_math_fabs(x) fabs(x)
#define core_math_fabsf(x) fabsf(x)
#define core_math_floor(x) floor(x)
#define core_math_inff() ((float)INFINITY)
#define core_math_copysignf copysignf
#define core_math_copysign copysign
#define core_math_round round
#define core_math_roundf roundf
#define core_math_sqrt sqrt
#define core_math_sqrtf sqrtf
#define core_math_isnan isnan
static inline unsigned hx_pow_ctz32(uint32_t x) {
    unsigned long index;
    if (!_BitScanForward(&index, x ? x : 1u)) return 32u;
    return x ? (unsigned)index : 32u;
}
static inline unsigned hx_pow_ctz64(uint64_t x) {
    unsigned long index;
    if (!_BitScanForward64(&index, x ? x : 1ull)) return 64u;
    return x ? (unsigned)index : 64u;
}
static inline unsigned hx_pow_clz64(uint64_t x) {
    unsigned long index;
    return _BitScanReverse64(&index, x) ? 63u - (unsigned)index : 64u;
}
static inline unsigned core_math_clz32(uint32_t x) {
    unsigned long index;
    return _BitScanReverse(&index, x) ? 31u - (unsigned)index : 32u;
}
static inline int hx_u64_mul_overflow(uint64_t a, uint64_t b, uint64_t *result) {
    uint64_t hi;
    *result = _umul128(a, b, &hi);
    return hi != 0;
}
#else
#define core_math_expect(x, v) __builtin_expect((x), (v))
#define core_math_clzll(x) ((uint64_t)(x) ? (unsigned)__builtin_clzll((uint64_t)(x)) : 64u)
#define core_math_ctz(x) __builtin_ctz((x))
#define core_math_ctzll(x) __builtin_ctzll((x))
#define core_math_fabs(x) __builtin_fabs(x)
#define core_math_fabsf(x) __builtin_fabsf(x)
#define core_math_floor(x) __builtin_floor(x)
#define core_math_inff() __builtin_inff()
#define core_math_copysignf __builtin_copysignf
#define core_math_copysign __builtin_copysign
#define core_math_round __builtin_round
#define core_math_roundf __builtin_roundf
#define core_math_sqrt __builtin_sqrt
#define core_math_sqrtf __builtin_sqrtf
#define core_math_isnan __builtin_isnan
#define hx_u64_mul_overflow(a, b, r) __builtin_mul_overflow((a), (b), (r))
#define core_math_clz32(x) ((unsigned)__builtin_clz((unsigned)(x)))
#endif
