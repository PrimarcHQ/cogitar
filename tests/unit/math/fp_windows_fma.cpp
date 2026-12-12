#include "fp_oracle.hpp"

#if defined(HX_COMPILER_MSVC)
extern "C" float cogitar_test_fused_lane(float a, float b, float c);
extern "C" void cogitar_test_fused_vector(void* out, const void* a, const void* b, const void* c);
#else
#include <immintrin.h>
#endif

namespace hx::test::fp {
namespace {

HX_TARGET("avx,fma") HX_NOINLINE f32 fused_lane(f32 a, f32 b, f32 c) noexcept {
#if defined(HX_COMPILER_MSVC)
    return cogitar_test_fused_lane(a, b, c);
#else
    return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)));
#endif
}

}

// The CRT can round differently from a single fused operation. Check each lane independently.
HX_TARGET("avx,fma") Vec4 scalar_fused(Vec4 a, Vec4 b, Vec4 c) noexcept {
    return {fused_lane(a.x, b.x, c.x), fused_lane(a.y, b.y, c.y),
            fused_lane(a.z, b.z, c.z), fused_lane(a.w, b.w, c.w)};
}

#if defined(HX_COMPILER_MSVC)
math::Vec4 packed_fused(math::Vec4 a, math::Vec4 b, math::Vec4 c) noexcept {
    math::Vec4 result{};
    cogitar_test_fused_vector(&result, &a, &b, &c);
    return result;
}
#endif

}
