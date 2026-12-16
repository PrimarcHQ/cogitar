#pragma once

#include "cogitar/math/rot2.hpp"

#include <cmath>
#include <limits>
#include <optional>

namespace hx::math {

struct Mat2 {
    Vec2 columns[2];
};

static_assert(sizeof(Mat2) == 16);

[[nodiscard]] constexpr Vec2 operator*(const Mat2& m, Vec2 v) noexcept {
    return m.columns[0] * v.x + m.columns[1] * v.y;
}

namespace detail {
// Products of finite binary32 inputs fit exactly, even at extreme scales.
[[nodiscard]] constexpr f64 det2(Vec2 a, Vec2 b) noexcept {
    return f64(a.x) * f64(b.y) - f64(a.y) * f64(b.x);
}
}

// Reject singular matrices and non-finite or out-of-range inverses before narrowing.
[[nodiscard]] constexpr std::optional<Mat2> try_inverse(const Mat2& m) noexcept {
    const auto& [a, b] = m.columns;
    const f64 det = detail::det2(a, b);
    if (det == 0 || !std::isfinite(det)) return std::nullopt;
    const Vec2d x = to_f64(Vec2{b.y, -a.y}) / det;
    const Vec2d y = to_f64(Vec2{-b.x, a.x}) / det;
    constexpr f64 limit = f64(std::numeric_limits<f32>::max());
    for (const f64 value : {x.x, x.y, y.x, y.y}) {
        if (value < -limit || value > limit) return std::nullopt;
    }
    return Mat2{{to_f32(x), to_f32(y)}};
}

[[nodiscard]] constexpr Mat2 inverse(const Mat2& m) noexcept {
    const auto result = try_inverse(m);
    HX_CHECK(result.has_value());
    return *result;
}

// Singular constraint blocks contribute zero impulse. Otherwise both the
// inverse and the solution must fit in binary32 when requested.
[[nodiscard]] constexpr Mat2 inverse_or_zero(const Mat2& m) noexcept {
    if (detail::det2(m.columns[0], m.columns[1]) == 0) return {};
    return inverse(m);
}

[[nodiscard]] constexpr Vec2 solve(const Mat2& m, Vec2 rhs) noexcept {
    const auto& [a, b] = m.columns;
    const f64 det = detail::det2(a, b);
    if (det == 0) return {};
    return to_f32(Vec2d{detail::det2(rhs, b) / det, detail::det2(a, rhs) / det});
}

}
