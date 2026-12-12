#pragma once

#include <stdint.h>

#if !defined(__BYTE_ORDER__)
#define __ORDER_LITTLE_ENDIAN__ 1234
#define __ORDER_BIG_ENDIAN__ 4321
#define __BYTE_ORDER__ __ORDER_LITTLE_ENDIAN__
#endif

#ifndef UINT128_T
#define UINT128_T

#if defined(_MSC_VER) && !defined(__clang__)
#include "wide_uint.h"
#define U128_ADD wide_add
#define U128_SUB wide_sub
#define U128_LT wide_lt
#define U128_SHL wide_shl
#define U128_SHR wide_shr
#define U128_MUL_U64(a, b) wide_mul64((a), (b))
#define U128_FROM_U64(x) wide_make((x), 0)
#define U128_OR_SHR1(x) wide_or_shr_one(x)
#define U128_LO_MASK(x) wide_make((x).lo, 0)
#define U128_TO_U64(x) ((x).lo)
#define U128_HIGH64(x) wide_shr_lo((x), 64)
#define U128_SHR_LO64(x, n) wide_shr_lo((x), (n))
#define U128_CMP(a, b) (wide_lt((a), (b)) ? -1 : wide_lt((b), (a)) ? 1 : 0)
#define U128_OR(a, b) wide_or((a), (b))
#define U128_IS_ZERO(a) wide_is_zero(a)
#define U128_NONZERO(a) wide_nonzero(a)
#define U128_MSB(a) wide_msb(a)
#define U128_PACK_HI_LO(hi64, lo64) wide_make_hi_lo((hi64), (lo64))
#define U128_SHL1_OR_MSB(a, b) wide_shl1_or_msb((a), (b))
static inline int cmpu128(u128 left, u128 right) { return U128_CMP(left, right); }
static inline u128 u128_carry_add(u128 carry, int bit) {
  return U128_ADD(carry, U128_FROM_U64((uint64_t)bit));
}
#elif (defined(__clang__) && __clang_MAJOR__ >= 14) ||                                           \
    (defined(__GNUC__) && __GNUC__ >= 14 && defined(__BITINT_MAXWIDTH__) && __BITINT_MAXWIDTH__ >= 128)
typedef unsigned _BitInt(128) u128;
#define U128_ADD(a, b) ((a) + (b))
#define U128_SUB(a, b) ((a) - (b))
#define U128_LT(a, b) ((a) < (b))
#define U128_SHL(a, n) ((a) << (n))
#define U128_SHR(a, n) ((a) >> (n))
#define U128_MUL_U64(a, b) ((u128)(uint64_t)(a) * (uint64_t)(b))
#define U128_FROM_U64(x) ((u128)(uint64_t)(x))
#define U128_OR_SHR1(a) (((u128)1 << 127) | ((a) >> 1))
#define U128_LO_MASK(a) ((a) & (u128)0xffffffffffffffffu)
#define U128_TO_U64(a) ((uint64_t)(a))
#define U128_HIGH64(x) ((uint64_t)U128_SHR((x), 64))
#define U128_SHR_LO64(x, n) U128_TO_U64(U128_SHR((x), (n)))
#define U128_CMP(a, b) (((a) > (b)) - ((a) < (b)))
static inline int cmpu128(u128 left, u128 right) { return U128_CMP(left, right); }
#else
typedef unsigned __int128 u128;
#define U128_ADD(a, b) ((a) + (b))
#define U128_SUB(a, b) ((a) - (b))
#define U128_LT(a, b) ((a) < (b))
#define U128_SHL(a, n) ((a) << (n))
#define U128_SHR(a, n) ((a) >> (n))
#define U128_MUL_U64(a, b) ((u128)(uint64_t)(a) * (uint64_t)(b))
#define U128_FROM_U64(x) ((u128)(uint64_t)(x))
#define U128_OR_SHR1(a) (((u128)1 << 127) | ((a) >> 1))
#define U128_LO_MASK(a) ((a) & (u128)0xffffffffffffffffu)
#define U128_TO_U64(a) ((uint64_t)(a))
#define U128_HIGH64(x) ((uint64_t)U128_SHR((x), 64))
#define U128_SHR_LO64(x, n) U128_TO_U64(U128_SHR((x), (n)))
#define U128_CMP(a, b) (((a) > (b)) - ((a) < (b)))
static inline int cmpu128(u128 left, u128 right) { return U128_CMP(left, right); }
#endif

#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
typedef union {
    u128 r;
    struct {
        uint64_t l;
        uint64_t h;
    };
} uint128_t;
#else
typedef union {
    u128 r;
    struct {
        uint64_t h;
        uint64_t l;
    };
} uint128_t;
#endif

static inline uint64_t addu_128(uint128_t left, uint128_t right, uint128_t* result) {
    result->r = U128_ADD(left.r, right.r);
    return U128_LT(result->r, left.r);
}

static inline uint64_t subu_128(uint128_t left, uint128_t right, uint128_t* result) {
    result->r = U128_SUB(left.r, right.r);
    return U128_LT(left.r, result->r);
}

#endif
