#include "cogitar/math/transcendental.hpp"

#include "cogitar/base/types.hpp"
#include "scalar_kernels.hpp"

#include <cmath>

#include <bit>

extern "C" {
double hx_arm_exp(double) noexcept;
double hx_arm_log(double) noexcept;
}

namespace hx::math {
namespace {

f32 canonical_nan(f32 value) noexcept {
    return std::isnan(value) ? std::bit_cast<f32>(u32{0x7fc00000}) : value;
}

f64 canonical_nan(f64 value) noexcept {
    return std::isnan(value) ? std::bit_cast<f64>(u64{0x7ff8000000000000}) : value;
}

}

f32 sin(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(sin_f32)(x));
}

f64 sin(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(sin_f64)(x));
}

f32 cos(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(cos_f32)(x));
}

f64 cos(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(cos_f64)(x));
}

f32 tan(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(tan_f32)(x));
}

f64 tan(f64 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(tan_f64)(x));
}

f32 exp(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(exp_f32)(x));
}

f64 exp(f64 x) noexcept {
    return hx_arm_exp(x);
}

f32 log(f32 x) noexcept {
    return canonical_nan(HX_SCALAR_KERNEL(log_f32)(x));
}

f64 log(f64 x) noexcept {
    return hx_arm_log(x);
}

Vec4 tan(Vec4 x) noexcept {
    return Vec4{.x = tan(x.x), .y = tan(x.y), .z = tan(x.z), .w = tan(x.w)};
}

Vec2d tan(Vec2d x) noexcept {
    return Vec2d{.x = tan(x.x), .y = tan(x.y)};
}

}

