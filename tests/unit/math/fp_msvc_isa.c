#include <immintrin.h>
#include <string.h>

float cogitar_test_fused_lane(float a, float b, float c) {
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
}

void cogitar_test_fused_vector(void *out, const void *a, const void *b, const void *c) {
    __m128 x, y, z;
    memcpy(&x, a, sizeof x);
    memcpy(&y, b, sizeof y);
    memcpy(&z, c, sizeof z);
    const __m128 result = _mm_fmadd_ps(x, y, z);
    memcpy(out, &result, sizeof result);
}
