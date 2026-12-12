#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"

#include <cmath>
#include <limits>
#include <type_traits>

namespace hx::math {

struct Vec2d {
    f64 x, y;
    friend constexpr bool operator==(Vec2d, Vec2d) noexcept = default;
};

struct Vec3d {
    f64 x, y, z;
    friend constexpr bool operator==(Vec3d, Vec3d) noexcept = default;
};

struct Vec4d {
    f64 x, y, z, w;
    friend constexpr bool operator==(Vec4d, Vec4d) noexcept = default;
};

static_assert(sizeof(Vec2d) == 16 && sizeof(Vec3d) == 24 && sizeof(Vec4d) == 32);

template <class V>
concept DoubleVector =
    std::is_same_v<V, Vec2d> || std::is_same_v<V, Vec3d> || std::is_same_v<V, Vec4d>;

namespace detail {

template <DoubleVector V, class F>
constexpr V map_double(const V& a, const V& b, F fn) noexcept {
    if constexpr (std::is_same_v<V, Vec2d>) {
        return {fn(a.x, b.x), fn(a.y, b.y)};
    } else if constexpr (std::is_same_v<V, Vec3d>) {
        return {fn(a.x, b.x), fn(a.y, b.y), fn(a.z, b.z)};
    } else {
        return {fn(a.x, b.x), fn(a.y, b.y), fn(a.z, b.z), fn(a.w, b.w)};
    }
}

constexpr f32 narrow_component(f64 value) noexcept {
    constexpr auto limit = static_cast<f64>(std::numeric_limits<f32>::max());
    HX_CHECK(-limit <= value && value <= limit);
    return static_cast<f32>(value);
}

}

template <DoubleVector V>
[[nodiscard]] constexpr V operator+(const V& a, const V& b) noexcept {
    return detail::map_double(a, b, [](f64 left, f64 right) { return left + right; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator-(const V& a, const V& b) noexcept {
    return detail::map_double(a, b, [](f64 left, f64 right) { return left - right; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator-(const V& v) noexcept {
    return detail::map_double(v, v, [](f64 value, f64) { return -value; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator*(const V& a, const V& b) noexcept {
    return detail::map_double(a, b, [](f64 left, f64 right) { return left * right; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator*(const V& v, f64 scale) noexcept {
    return detail::map_double(v, v, [scale](f64 value, f64) { return value * scale; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator*(f64 scale, const V& v) noexcept {
    return detail::map_double(v, v, [scale](f64 value, f64) { return scale * value; });
}

template <DoubleVector V>
[[nodiscard]] constexpr V operator/(const V& v, f64 scale) noexcept {
    return detail::map_double(v, v, [scale](f64 value, f64) { return value / scale; });
}

// Match the f32 reduction order for reproducible transforms.
template <DoubleVector V>
[[nodiscard]] constexpr f64 dot(const V& a, const V& b) noexcept {
    const f64 sum = a.x * b.x + a.y * b.y;
    if constexpr (std::is_same_v<V, Vec2d>) {
        return sum;
    } else if constexpr (std::is_same_v<V, Vec3d>) {
        return sum + a.z * b.z;
    } else {
        return (sum + a.z * b.z) + a.w * b.w;
    }
}

template <DoubleVector V>
[[nodiscard]] constexpr f64 length_squared(const V& v) noexcept {
    return dot(v, v);
}

template <DoubleVector V>
[[nodiscard]] inline f64 length(const V& v) noexcept {
    return std::sqrt(length_squared(v));
}

template <DoubleVector V>
[[nodiscard]] inline V normalize(const V& v) noexcept {
    const f64 norm = length(v);
    HX_ASSERT(std::isfinite(norm));
    HX_ASSERT(norm > 0.0);
    return v / norm;
}

template <DoubleVector V>
[[nodiscard]] inline bool is_finite(const V& v) noexcept {
    if (!std::isfinite(v.x) || !std::isfinite(v.y)) return false;
    if constexpr (!std::is_same_v<V, Vec2d>) {
        if (!std::isfinite(v.z)) return false;
    }
    if constexpr (std::is_same_v<V, Vec4d>) {
        return std::isfinite(v.w);
    }
    return true;
}

// Allow for a unit vector widened from float.
inline constexpr f64 vec3d_unit_tolerance = 1e-6;

[[nodiscard]] inline bool is_unit(const Vec3d& v) noexcept {
    return std::fabs(length(v) - 1.0) <= vec3d_unit_tolerance;
}

[[nodiscard]] constexpr Vec3d cross(const Vec3d& a, const Vec3d& b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

// The final-row cofactor orientation gives cross(e_x, e_y, e_z) = -e_w.
[[nodiscard]] constexpr Vec4d cross(const Vec4d& a, const Vec4d& b, const Vec4d& c) noexcept {
    const f64 xy = b.x * c.y - b.y * c.x;
    const f64 xz = b.x * c.z - b.z * c.x;
    const f64 xw = b.x * c.w - b.w * c.x;
    const f64 yz = b.y * c.z - b.z * c.y;
    const f64 yw = b.y * c.w - b.w * c.y;
    const f64 zw = b.z * c.w - b.w * c.z;
    return {a.y * zw - a.z * yw + a.w * yz,
            -(a.x * zw - a.z * xw + a.w * xz),
            a.x * yw - a.y * xw + a.w * xy,
            -(a.x * yz - a.y * xz + a.z * xy)};
}

[[nodiscard]] constexpr Vec4d extend(const Vec3d& v, f64 w) noexcept {
    return {v.x, v.y, v.z, w};
}

[[nodiscard]] constexpr Vec3d truncate(const Vec4d& v) noexcept {
    return {v.x, v.y, v.z};
}

// Widening is exact for finite lanes. Narrowing requires finite f32-range lanes and rounds
// to nearest, ties to even, in Cogitar's IEEE environment; subnormal results and signed zero
// are preserved. The same rules apply to the matrix and quaternion conversions.
[[nodiscard]] constexpr Vec2d to_f64(Vec2 v) noexcept {
    return {static_cast<f64>(v.x), static_cast<f64>(v.y)};
}

[[nodiscard]] constexpr Vec3d to_f64(Vec3 v) noexcept {
    return {static_cast<f64>(v.x), static_cast<f64>(v.y), static_cast<f64>(v.z)};
}

[[nodiscard]] constexpr Vec4d to_f64(Vec4 v) noexcept {
    return {static_cast<f64>(v.x), static_cast<f64>(v.y), static_cast<f64>(v.z),
            static_cast<f64>(v.w)};
}

[[nodiscard]] constexpr Vec2 to_f32(const Vec2d& v) noexcept {
    return {detail::narrow_component(v.x), detail::narrow_component(v.y)};
}

[[nodiscard]] constexpr Vec3 to_f32(const Vec3d& v) noexcept {
    return {detail::narrow_component(v.x), detail::narrow_component(v.y),
            detail::narrow_component(v.z)};
}

[[nodiscard]] constexpr Vec4 to_f32(const Vec4d& v) noexcept {
    return {detail::narrow_component(v.x), detail::narrow_component(v.y),
            detail::narrow_component(v.z), detail::narrow_component(v.w)};
}

[[nodiscard]] constexpr Vec3d widen(Vec3 v) noexcept {
    return to_f64(v);
}

}
