#pragma once

#include "cogitar/base/compiler.h"

#include <immintrin.h>
#include <stddef.h>
#include <string.h>

#ifdef __cplusplus
namespace hx::math::detail {
#define HX_MATRIX_AVX2_INLINE HX_TARGET("avx2,fma") inline
#else
#define HX_MATRIX_AVX2_INLINE HX_TARGET("avx2,fma") static inline
#endif

// The C dispatch entry and AVX2 callers share the same fused multiply-add sequence.
HX_MATRIX_AVX2_INLINE __m256 matrix_avx2_column(const void* matrix, size_t index) {
    __m128 value;
    memcpy(&value, (const unsigned char*)matrix + index * sizeof value, sizeof value);
    return _mm256_set_m128(value, value);
}

HX_MATRIX_AVX2_INLINE __m256 matrix_avx2_fused_pair(__m256 c0, __m256 c1, __m256 c2, __m256 c3,
                                                    __m256 b) {
    const __m256 x = _mm256_mul_ps(c0, _mm256_permute_ps(b, _MM_SHUFFLE(0, 0, 0, 0)));
    const __m256 xy = _mm256_fmadd_ps(c1, _mm256_permute_ps(b, _MM_SHUFFLE(1, 1, 1, 1)), x);
    const __m256 xyz = _mm256_fmadd_ps(c2, _mm256_permute_ps(b, _MM_SHUFFLE(2, 2, 2, 2)), xy);
    return _mm256_fmadd_ps(c3, _mm256_permute_ps(b, _MM_SHUFFLE(3, 3, 3, 3)), xyz);
}

HX_MATRIX_AVX2_INLINE void matrix_avx2_fused(void* out, const void* lhs, const void* rhs) {
    const __m256 c0 = matrix_avx2_column(lhs, 0);
    const __m256 c1 = matrix_avx2_column(lhs, 1);
    const __m256 c2 = matrix_avx2_column(lhs, 2);
    const __m256 c3 = matrix_avx2_column(lhs, 3);
    for (size_t offset = 0; offset < 4 * sizeof(__m128); offset += sizeof(__m256)) {
        __m256 b;
        memcpy(&b, (const unsigned char*)rhs + offset, sizeof b);
        const __m256 result = matrix_avx2_fused_pair(c0, c1, c2, c3, b);
        memcpy((unsigned char*)out + offset, &result, sizeof result);
    }
}

#undef HX_MATRIX_AVX2_INLINE
#ifdef __cplusplus
}
#endif
