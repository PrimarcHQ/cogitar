#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vecd.hpp"

namespace hx::math {

struct Quatd {
    f64 x, y, z, w;
    friend constexpr bool operator==(Quatd, Quatd) noexcept = default;
};

static_assert(sizeof(Quatd) == 32);

inline constexpr Quatd quatd_identity{0, 0, 0, 1};

// Widened f32 unit inputs can differ from their f32 squared norm by the rounding
// in four products and three nonnegative additions near one.
inline constexpr f64 unit_quatd_tolerance = static_cast<f64>(unit_quat_tolerance) + 4.0 * 0x1p-23;

[[nodiscard]] constexpr Quatd operator*(const Quatd& a, const Quatd& b) noexcept {
    const f64 w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    const f64 x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    const f64 y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    const f64 z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return {x, y, z, w};
}

[[nodiscard]] constexpr f64 dot(const Quatd& a, const Quatd& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

[[nodiscard]] inline f64 length(const Quatd& q) noexcept {
    return length(Vec4d{q.x, q.y, q.z, q.w});
}

[[nodiscard]] inline bool is_finite(const Quatd& q) noexcept {
    return is_finite(Vec4d{q.x, q.y, q.z, q.w});
}

[[nodiscard]] inline Quatd normalize(const Quatd& q) noexcept {
    const Vec4d v = normalize(Vec4d{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

[[nodiscard]] constexpr Vec3d rotate(const Quatd& unit_q, const Vec3d& v) noexcept {
    const Vec3d u{unit_q.x, unit_q.y, unit_q.z};
    const Vec3d t = cross(u, v) * 2.0;
    return v + t * unit_q.w + cross(u, t);
}

[[nodiscard]] Quatd quat_from_axis_angle(const Vec3d& unit_axis, f64 angle_rad) noexcept;
[[nodiscard]] Quatd nlerp(const Quatd& a, const Quatd& b, f64 t) noexcept;

// Requires unit inputs and t in [0, 1]. When 1 - abs(dot(a, b)) is at or below the f32
// threshold (1e-4f widened to f64), the shortest-hemisphere blend is normalized linear
// interpolation rather than the exact arc. At zero dot (180 degrees), the stored signs
// choose the arc, unlike transform slerp's sign-independent tie break.
[[nodiscard]] Quatd slerp(const Quatd& unit_a, const Quatd& unit_b, f64 t) noexcept;

[[nodiscard]] constexpr Quatd to_f64(Quat q) noexcept {
    const Vec4d v = to_f64(Vec4{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

[[nodiscard]] constexpr Quat to_f32(const Quatd& q) noexcept {
    const Vec4 v = to_f32(Vec4d{q.x, q.y, q.z, q.w});
    return {v.x, v.y, v.z, v.w};
}

}
