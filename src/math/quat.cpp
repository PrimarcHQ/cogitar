#include "cogitar/math/quat.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "scalar_kernels.hpp"

#include <algorithm>
#include <cmath>

namespace hx::math {

Quat quat_from_axis_angle(Vec3 unit_axis, f32 angle_rad) noexcept {
    HX_ASSERT(is_finite(unit_axis));
    HX_ASSERT(detail::abs_f32(length(unit_axis) - 1.0f) <= unit_axis_tolerance);
    const f32 half_angle_rad = angle_rad * 0.5f;
    const auto [s, c] = HX_SCALAR_KERNEL(sincos_f32)(half_angle_rad);
    return Quat{.x = unit_axis.x * s, .y = unit_axis.y * s, .z = unit_axis.z * s, .w = c};
}

f32 length(Quat q) noexcept {
    return std::sqrt(dot(q, q));
}

Quat normalize(Quat q) noexcept {
    const f32 length_value = length(q);
    HX_ASSERT(std::isfinite(length_value));
    HX_ASSERT(length_value > 0.0f);
    return Quat{.x = q.x / length_value,
                .y = q.y / length_value,
                .z = q.z / length_value,
                .w = q.w / length_value};
}

Quat inverse(Quat q) noexcept {
    const f32 norm_squared = dot(q, q);
    HX_ASSERT(std::isfinite(norm_squared));
    HX_ASSERT(norm_squared > 0.0f);
    const Quat c = conjugate(q);
    return Quat{.x = c.x / norm_squared,
                .y = c.y / norm_squared,
                .z = c.z / norm_squared,
                .w = c.w / norm_squared};
}

Quat nlerp(Quat a, Quat b, f32 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(is_finite(a));
    HX_ASSERT(is_finite(b));
    if (dot(a, b) < 0.0f) {
        b = Quat{.x = -b.x, .y = -b.y, .z = -b.z, .w = -b.w};
    }
    const Quat blended{.x = a.x + (b.x - a.x) * t,
                       .y = a.y + (b.y - a.y) * t,
                       .z = a.z + (b.z - a.z) * t,
                       .w = a.w + (b.w - a.w) * t};
    return normalize(blended);
}

// Hemisphere flip and near-parallel gate follow Jolt Physics v5.7.0 Quat::SLERP (Quat.inl:346).
Quat slerp(Quat unit_a, Quat unit_b, f32 t) noexcept {
    HX_ASSERT(std::isfinite(t));
    HX_ASSERT(t >= 0.0f && t <= 1.0f);
    HX_ASSERT(is_finite(unit_a));
    HX_ASSERT(is_finite(unit_b));
    HX_ASSERT(detail::abs_f32(dot(unit_a, unit_a) - 1.0f) <= unit_quat_tolerance);
    HX_ASSERT(detail::abs_f32(dot(unit_b, unit_b) - 1.0f) <= unit_quat_tolerance);
    Quat b = unit_b;
    f32 cos_omega = dot(unit_a, b);
    if (cos_omega < 0.0f) {
        b = Quat{.x = -b.x, .y = -b.y, .z = -b.z, .w = -b.w};
        cos_omega = -cos_omega;
    }
    cos_omega = std::clamp(cos_omega, -1.0f, 1.0f);
    if (1.0f - cos_omega > slerp_near_parallel_one_minus_dot) {
        const f32 omega = acos(cos_omega);
        // sin(omega) = sqrt((1-cos)(1+cos)) (DirectXMath XMQuaternionSlerpV); one reciprocal.
        const f32 sin_omega = std::sqrt((1.0f - cos_omega) * (1.0f + cos_omega));
        const f32 inv_sin_omega = 1.0f / sin_omega;
        const f32 weight_a = sin((1.0f - t) * omega) * inv_sin_omega;
        const f32 weight_b = sin(t * omega) * inv_sin_omega;
        return Quat{.x = weight_a * unit_a.x + weight_b * b.x,
                    .y = weight_a * unit_a.y + weight_b * b.y,
                    .z = weight_a * unit_a.z + weight_b * b.z,
                    .w = weight_a * unit_a.w + weight_b * b.w};
    }
    const Quat blended{.x = unit_a.x + (b.x - unit_a.x) * t,
                       .y = unit_a.y + (b.y - unit_a.y) * t,
                       .z = unit_a.z + (b.z - unit_a.z) * t,
                       .w = unit_a.w + (b.w - unit_a.w) * t};
    return normalize(blended);
}

bool is_finite(Quat q) noexcept {
    return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) &&
           std::isfinite(q.w);
}

}
