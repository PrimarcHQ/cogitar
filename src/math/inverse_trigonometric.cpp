#include "cogitar/math/transcendental.hpp"

#include "cogitar/math/simd_vectors.hpp"
#include "cogitar/math/vec.hpp"
#include "scalar_kernels.hpp"

#include <bit>
#include <cmath>

namespace hx::math {
namespace {

f32 canonical_nan(f32 value) noexcept {
    return std::isnan(value) ? std::bit_cast<f32>(u32{0x7fc00000}) : value;
}

f64 canonical_nan(f64 value) noexcept {
    return std::isnan(value) ? std::bit_cast<f64>(u64{0x7ff8000000000000}) : value;
}

}

f32 asin(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(asin_f32)(x));
}

f64 asin(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(asin_f64)(x));
}

f32 acos(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(acos_f32)(x));
}

f64 acos(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(acos_f64)(x));
}

f32 atan(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(atan_f32)(x));
}

f64 atan(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(atan_f64)(x));
}

f32 atan2(f32 y, f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(atan2_f32)(y, x));
}

f64 atan2(f64 y, f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(atan2_f64)(y, x));
}

}

namespace hx::simd {

// Reuse the scalar hard-to-round paths so every lane has the scalar result.
math::Vec4 asin(math::Vec4 x) noexcept {
    return {math::asin(x.x), math::asin(x.y), math::asin(x.z), math::asin(x.w)};
}

Vec2d asin(Vec2d x) noexcept {
    return {math::asin(x.x), math::asin(x.y)};
}

math::Vec4 acos(math::Vec4 x) noexcept {
    return {math::acos(x.x), math::acos(x.y), math::acos(x.z), math::acos(x.w)};
}

Vec2d acos(Vec2d x) noexcept {
    return {math::acos(x.x), math::acos(x.y)};
}

math::Vec4 atan(math::Vec4 x) noexcept {
    return {math::atan(x.x), math::atan(x.y), math::atan(x.z), math::atan(x.w)};
}

Vec2d atan(Vec2d x) noexcept {
    return {math::atan(x.x), math::atan(x.y)};
}

math::Vec4 atan2(math::Vec4 y, math::Vec4 x) noexcept {
    return {math::atan2(y.x, x.x), math::atan2(y.y, x.y),
            math::atan2(y.z, x.z), math::atan2(y.w, x.w)};
}

Vec2d atan2(Vec2d y, Vec2d x) noexcept {
    return {math::atan2(y.x, x.x), math::atan2(y.y, x.y)};
}

}
