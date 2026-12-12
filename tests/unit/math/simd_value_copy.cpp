#if !defined(HX_TARGET_LEVEL) && !defined(HX_SIMD_FORCE_SCALAR)
#define HX_SIMD_FORCE_SCALAR
#endif

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/simd_matrix.hpp"
#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/vec.hpp"
#include "simd_rows.hpp"

#if defined(HX_USE_F16C) || !defined(HX_TARGET_LEVEL)
#include "cogitar/math/simd_half.hpp"
#endif

namespace hx::test::simd_values {
namespace {

using namespace hx::simd::HX_SIMD_VALUE_NAMESPACE;

template <class T, class L, class R, auto Op>
void binary(T* out, const L* lhs, const R* rhs, usize count) noexcept {
    for (usize i = 0; i < count; ++i) {
        out[i] = Op(lhs[i], rhs[i]);
    }
}

template <class T, class S, auto Op>
void unary(T* out, const S* in, usize count) noexcept {
    for (usize i = 0; i < count; ++i) {
        out[i] = Op(in[i]);
    }
}

consteval Functions make_functions() noexcept {
    using namespace hx::math;
    using namespace hx::simd;
    return {
        .mat = binary<Mat4x4, Mat4x4, Mat4x4,
                      [](const Mat4x4& a, const Mat4x4& b) { return multiply(a, b); }>,
        .vec = binary<Vec4, Mat4x4, Vec4, [](const Mat4x4& a, Vec4 b) { return multiply(a, b); }>,
        .quat = binary<Quat, Quat, Quat, [](Quat a, Quat b) { return multiply(a, b); }>,
        .min = binary<Vec4, Vec4, Vec4, simd::min>,
        .max = binary<Vec4, Vec4, Vec4, simd::max>,
        .add_u32 = binary<UVec4, UVec4, UVec4, [](UVec4 a, UVec4 b) { return add(a, b); }>,
#if defined(HX_USE_F16C) || !defined(HX_TARGET_LEVEL)
        .narrow = unary<Half8, Float8, narrow_half>,
        .widen = unary<Float8, Half8, widen_half>,
#endif
    };
}

constexpr auto off = make_functions();
#if defined(HX_USE_AVX2)
constexpr Functions on{.fma = fused_witness};
#endif

}

namespace HX_SIMD_VALUE_NAMESPACE {
const Functions* plain() noexcept {
    return &off;
}

#if defined(HX_USE_AVX2)
const Functions* fused() noexcept {
    return &on;
}
#endif
}

}
