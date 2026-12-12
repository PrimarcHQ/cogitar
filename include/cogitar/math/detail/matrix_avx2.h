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

// The C dispatch entry and AVX2 callers must use the same two fused steps.
HX_MATRIX_AVX2_INLINE __m256 matrix_avx2_column(const void* matrix, size_t index) {
    __m128 value;
    memcpy(&value, (const unsigned char*)matrix + index * sizeof value, sizeof value);
    return _mm256_set_m128(value, value);
}

HX_MATRIX_AVX2_INLINE void matrix_avx2_fused(void* out, const void* lhs, const void* rhs) {
    const __m256 c0 = matrix_avx2_column(lhs, 0);
    const __m256 c1 = matrix_avx2_column(lhs, 1);
    const __m256 c2 = matrix_avx2_column(lhs, 2);
    const __m256 c3 = matrix_avx2_column(lhs, 3);
    for (size_t offset = 0; offset < 4 * sizeof(__m128); offset += sizeof(__m256)) {
        __m256 b;
        memcpy(&b, (const unsigned char*)rhs + offset, sizeof b);
        __m256 x = _mm256_mul_ps(c0, _mm256_permute_ps(b, _MM_SHUFFLE(0, 0, 0, 0)));
        __m256 y = _mm256_mul_ps(c1, _mm256_permute_ps(b, _MM_SHUFFLE(1, 1, 1, 1)));
#if defined(__cplusplus) && !defined(HX_COMPILER_MSVC)
        // Even contracting consumers round the first two products independently.
        __asm__("" : "+x"(x), "+x"(y));
#endif
        const __m256 z = _mm256_permute_ps(b, _MM_SHUFFLE(2, 2, 2, 2));
        const __m256 w = _mm256_permute_ps(b, _MM_SHUFFLE(3, 3, 3, 3));
        const __m256 xyz = _mm256_fmadd_ps(c2, z, _mm256_add_ps(x, y));
        const __m256 result = _mm256_fmadd_ps(c3, w, xyz);
        memcpy((unsigned char*)out + offset, &result, sizeof result);
    }
}

#undef HX_MATRIX_AVX2_INLINE
#ifdef __cplusplus
}
#endif
