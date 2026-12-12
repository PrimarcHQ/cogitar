#pragma once

#include <stdint.h>
#include "cogitar/base/compiler.h"

#if defined(_WIN32)
#include <intrin.h>
#endif

// Keep the same arithmetic modulo 2^128 without relying on a C integer extension.
typedef struct { uint64_t lo, hi; } u128;
#define U128(low, high) { (low), (high) }

static inline u128 wide_make(uint64_t lo, uint64_t hi) {
  u128 r = U128(lo, hi);
  return r;
}

static inline u128 wide_add(u128 a, u128 b) {
  uint64_t lo = a.lo + b.lo;
  return wide_make(lo, a.hi + b.hi + (lo < a.lo));
}

static inline u128 wide_sub(u128 a, u128 b) {
  return wide_make(a.lo - b.lo, a.hi - b.hi - (a.lo < b.lo));
}

static inline int wide_lt(u128 a, u128 b) {
  return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}

static inline u128 wide_shl(u128 a, unsigned n) {
  if (n == 0) return a;
  if (n >= 64) return wide_make(0, a.lo << (n - 64));
  return wide_make(a.lo << n, (a.hi << n) | (a.lo >> (64 - n)));
}

static inline u128 wide_shr(u128 a, unsigned n) {
  if (n == 0) return a;
  if (n >= 128) return wide_make(0, 0);
  if (n >= 64) return wide_make(a.hi >> (n - 64), 0);
  return wide_make((a.lo >> n) | (a.hi << (64 - n)), a.hi >> n);
}

static inline u128 wide_or_shr_one(u128 value) {
  return wide_add(wide_make(0, 1ull << 63), wide_shr(value, 1));
}

// The vendored callers only need the low word after a right shift.
static inline uint64_t wide_shr_lo(u128 a, unsigned n) {
  if (n == 0) return a.lo;
  if (n >= 64) return a.hi >> (n - 64);
  return (a.lo >> n) | (a.hi << (64 - n));
}

static inline u128 wide_mul64(uint64_t a, uint64_t b) {
#if defined(_WIN32)
  uint64_t hi;
  uint64_t lo = _umul128(a, b, &hi);
  return wide_make(lo, hi);
#else
  __uint128_t product = (__uint128_t)a * b;
  return wide_make((uint64_t)product, (uint64_t)(product >> 64));
#endif
}

static inline u128 wide_mul_by64(u128 a, uint64_t b) {
  u128 r = wide_mul64(a.lo, b);
  r.hi += a.hi * b;
  return r;
}

// Match CORE-MATH's high product approximation: the two cross terms truncate separately.
static inline u128 wide_high_product(u128 a, u128 b) {
  u128 r = wide_add(wide_mul64(a.hi, b.hi), wide_make(wide_mul64(a.hi, b.lo).hi, 0));
  return wide_add(r, wide_make(wide_mul64(a.lo, b.hi).hi, 0));
}

static inline unsigned wide_clz64(uint64_t x) {
#if defined(_WIN32)
  unsigned long index;
  return _BitScanReverse64(&index, x) ? 63u - index : 64u;
#else
  return x ? (unsigned)__builtin_clzll(x) : 64u;
#endif
}

static inline int wide_is_zero(u128 value) { return !value.hi && !value.lo; }

static inline int wide_nonzero(u128 value) { return value.hi | value.lo ? 1 : 0; }

static inline unsigned wide_clz128(u128 value) {
  return value.hi ? wide_clz64(value.hi) : 64u + wide_clz64(value.lo);
}

static inline int wide_msb(u128 value) { return (int)(value.hi >> 63); }

static inline u128 wide_make_hi_lo(uint64_t high64, uint64_t low64) {
  return wide_make(low64, high64);
}

static inline u128 wide_shl1_or_msb(u128 upper, u128 lower) {
  uint64_t bit = lower.hi >> 63;
  return wide_add(wide_shl(upper, 1), wide_make(bit, 0));
}

static inline u128 wide_or(u128 left, u128 right) {
  return wide_make(left.lo | right.lo, left.hi | right.hi);
}

static inline void wide256_shr(u128 *high, u128 *low, unsigned shift) {
  if (shift == 0) return;
  if (shift >= 256u) {
    *high = wide_make(0, 0);
    *low = wide_make(0, 0);
    return;
  }
  if (shift >= 128u) {
    *low = wide_shr(*high, shift - 128u);
    *high = wide_make(0, 0);
    return;
  }
  u128 shr_low = wide_shr(*low, shift);
  u128 shl_high = wide_shl(*high, 128u - shift);
  *low = wide_or(shr_low, shl_high);
  *high = wide_shr(*high, shift);
}

static inline void wide256_shl(u128 *high, u128 *low, unsigned shift) {
  if (shift == 0) return;
  if (shift >= 256u) {
    *high = wide_make(0, 0);
    *low = wide_make(0, 0);
    return;
  }
  if (shift >= 128u) {
    *high = wide_shl(*low, shift - 128u);
    *low = wide_make(0, 0);
    return;
  }
  u128 shr_low = wide_shr(*low, 128u - shift);
  u128 shl_high = wide_shl(*high, shift);
  *high = wide_or(shl_high, shr_low);
  *low = wide_shl(*low, shift);
}
