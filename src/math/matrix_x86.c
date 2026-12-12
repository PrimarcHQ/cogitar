#include "matrix_x86.h"

#include "cogitar/base/compiler.h"

#include <immintrin.h>
#include <string.h>

// The C boundary keeps C++ inline definitions out of ISA-specific objects.
#if HX_TARGET_LEVEL == 2
typedef __m128 Packed;
#define MATRIX cogitar_matrix_v2
#define TARGET HX_TARGET("sse4.2")
#define SPLAT(v, lane) _mm_shuffle_ps(v, v, _MM_SHUFFLE(lane, lane, lane, lane))
#define MUL _mm_mul_ps
#define ADD _mm_add_ps
#elif HX_TARGET_LEVEL == 3
typedef __m256 Packed;
#define MATRIX_FUSED cogitar_matrix_v3_fused
#define TARGET HX_TARGET("avx2,fma")
#define SPLAT(v, lane) _mm256_permute_ps(v, _MM_SHUFFLE(lane, lane, lane, lane))
#define MUL _mm256_mul_ps
#define ADD _mm256_add_ps
#define FMA _mm256_fmadd_ps
#elif HX_TARGET_LEVEL == 4
typedef __m512 Packed;
#define MATRIX_FUSED cogitar_matrix_v4_fused
#define TARGET HX_TARGET("avx512f,avx512bw,avx512cd,avx512dq,avx512vl,fma")
#define SPLAT(v, lane) _mm512_permute_ps(v, _MM_SHUFFLE(lane, lane, lane, lane))
#define MUL _mm512_mul_ps
#define ADD _mm512_add_ps
#define FMA _mm512_fmadd_ps
#else
#error "Unknown x86 matrix kernel level."
#endif

static inline Packed column(const void *matrix, size_t index) {
    __m128 value;
    memcpy(&value, (const unsigned char *)matrix + index * sizeof value, sizeof value);
#if HX_TARGET_LEVEL == 4
    return _mm512_broadcast_f32x4(value);
#elif HX_TARGET_LEVEL == 3
    return _mm256_set_m128(value, value);
#else
    return value;
#endif
}

static inline void multiply(void *out, const void *lhs, const void *rhs, int fused) {
    const Packed c0 = column(lhs, 0);
    const Packed c1 = column(lhs, 1);
    const Packed c2 = column(lhs, 2);
    const Packed c3 = column(lhs, 3);
    for (size_t offset = 0; offset < 4 * sizeof(__m128); offset += sizeof(Packed)) {
        Packed b;
        memcpy(&b, (const unsigned char *)rhs + offset, sizeof b);
        const Packed xy = ADD(MUL(c0, SPLAT(b, 0)), MUL(c1, SPLAT(b, 1)));
        Packed result;
#if defined(MATRIX_FUSED)
        if (fused) {
            result = FMA(c3, SPLAT(b, 3), FMA(c2, SPLAT(b, 2), xy));
        } else
#else
        (void)fused;
#endif
        {
            result = ADD(ADD(xy, MUL(c2, SPLAT(b, 2))), MUL(c3, SPLAT(b, 3)));
        }
        memcpy((unsigned char *)out + offset, &result, sizeof result);
    }
}

// Simulation products are inline in the header, so only SSE4.2 keeps an unfused kernel, for the
// fast path of machines without FMA.
#if defined(MATRIX)
TARGET void MATRIX(void *out, const void *lhs, const void *rhs) {
    multiply(out, lhs, rhs, 0);
}
#endif

#if defined(MATRIX_FUSED)
TARGET void MATRIX_FUSED(void *out, const void *lhs, const void *rhs) {
    multiply(out, lhs, rhs, 1);
}
#endif
