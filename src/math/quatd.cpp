#include "cogitar/math/quatd.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/math/transcendental.hpp"
#include "scalar_kernels.hpp"

#include <algorithm>
#include <cmath>

namespace hx::math {
namespace {

Quatd flipped(const Quatd& q) noexcept {
    return {-q.x, -q.y, -q.z, -q.w};
}

Quatd normalized_blend(const Quatd& a, const Quatd& b, f64 t) noexcept {
    const Quatd blend{a.x + (b.x - a.x) * t,
                      a.y + (b.y - a.y) * t,
                      a.z + (b.z - a.z) * t,
                      a.w + (b.w - a.w) * t};
    return normalize(blend);
}

}

Quatd quat_from_axis_angle(const Vec3d& unit_axis, f64 angle_rad) noexcept {
    HX_ASSERT(is_unit(unit_axis));
    HX_ASSERT(std::isfinite(angle_rad));
    const f64 half_angle_rad = angle_rad * 0.5;
    const f64 sine = hx::math::sin(half_angle_rad);
    const f64 cosine = hx::math::cos(half_angle_rad);
    return {unit_axis.x * sine, unit_axis.y * sine, unit_axis.z * sine, cosine};
}

Quatd nlerp(const Quatd& a, const Quatd& b, f64 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(is_finite(a));
    HX_ASSERT(is_finite(b));
    return normalized_blend(a, dot(a, b) < 0.0 ? flipped(b) : b, t);
}

namespace detail {

Quatd slerp_f64_fallback(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(t >= 0.0 && t <= 1.0);
    HX_ASSERT(is_finite(unit_a));
    HX_ASSERT(is_finite(unit_b));
    HX_ASSERT(std::fabs(dot(unit_a, unit_a) - 1.0) <= unit_quatd_tolerance);
    HX_ASSERT(std::fabs(dot(unit_b, unit_b) - 1.0) <= unit_quatd_tolerance);
    f64 cos_omega = dot(unit_a, unit_b);
    const Quatd b = cos_omega < 0.0 ? flipped(unit_b) : unit_b;
    cos_omega = std::clamp(std::fabs(cos_omega), 0.0, 1.0);
    if (1.0 - cos_omega <= static_cast<f64>(slerp_near_parallel_one_minus_dot)) {
        return normalized_blend(unit_a, b, t);
    }
    const f64 omega = hx::math::acos(cos_omega);
    const f64 inv_sin_omega = 1.0 / std::sqrt((1.0 - cos_omega) * (1.0 + cos_omega));
    const auto [sine_a, sine_b] = HX_SCALAR_KERNEL(sin_pair_f64)((1.0 - t) * omega, t * omega);
    const f64 weight_a = sine_a * inv_sin_omega;
    const f64 weight_b = sine_b * inv_sin_omega;
    return {weight_a * unit_a.x + weight_b * b.x,
            weight_a * unit_a.y + weight_b * b.y,
            weight_a * unit_a.z + weight_b * b.z,
            weight_a * unit_a.w + weight_b * b.w};
}

}

}
