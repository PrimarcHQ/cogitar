#pragma once

#include "cogitar/math/rot2.hpp"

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

// Singular constraint blocks contribute zero impulse. Both operations return
// zero for a zero determinant; otherwise the result must fit in binary32.
[[nodiscard]] constexpr Mat2 inverse(const Mat2& m) noexcept {
    const auto& [a, b] = m.columns;
    const f64 det = detail::det2(a, b);
    if (det == 0) return {};
    return {{{f32(f64(b.y) / det), f32(-f64(a.y) / det)},
             {f32(-f64(b.x) / det), f32(f64(a.x) / det)}}};
}

[[nodiscard]] constexpr Vec2 solve(const Mat2& m, Vec2 rhs) noexcept {
    const auto& [a, b] = m.columns;
    const f64 det = detail::det2(a, b);
    if (det == 0) return {};
    return {f32(detail::det2(rhs, b) / det), f32(detail::det2(a, rhs) / det)};
}

}
