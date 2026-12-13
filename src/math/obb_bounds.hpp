#pragma once

#include "cogitar/math/obb.hpp"

#include <utility>

namespace hx::math::obb_bounds {

// A final directed f32 cast alone cannot recover a contribution lost to
// cancellation earlier, e.g. a tiny extent added to a large translation.
inline f64 up(f64 x) noexcept {
    return std::nextafter(x, std::numeric_limits<f64>::infinity());
}

inline f64 add_up(f64 a, f64 b) noexcept {
    // FastTwoSum gives the signed residual, keeping exactly representable
    // contacts exact instead of expanding every face by one f32 step.
    if (std::fabs(a) < std::fabs(b)) std::swap(a, b);
    const f64 sum = a + b;
    return b > sum - a ? up(sum) : sum;
}

inline f32 upper(f64 x) noexcept {
    HX_CHECK(std::fabs(x) <= static_cast<f64>(std::numeric_limits<f32>::max()));
    const f32 result = f32(x);
    return static_cast<f64>(result) < x ? std::nextafter(result, std::numeric_limits<f32>::infinity()) : result;
}

struct Range {
    f64 low, high;

    constexpr Range(f64 x) noexcept : low(x), high(x) {}
    constexpr Range(f64 a, f64 b) noexcept : low(a), high(b) {}
    f64 magnitude() const noexcept { return std::max(-low, high); }
};

inline Range operator+(Range a, Range b) noexcept {
    return {-add_up(-a.low, -b.low), add_up(a.high, b.high)};
}

inline Range operator-(Range a, Range b) noexcept {
    return a + Range{-b.high, -b.low};
}

inline Range operator*(Range a, Range b) noexcept {
    if (a.low == a.high && b.low == b.high) {
        const f64 p = a.low * b.low;
        const f64 residual = std::fma(a.low, b.low, -p);
        return {residual < 0 ? -up(-p) : p, residual > 0 ? up(p) : p};
    }
    if (a.magnitude() == 0 || b.magnitude() == 0) return 0;
    const auto [lo, hi] = std::minmax({a.low * b.low, a.low * b.high, a.high * b.low, a.high * b.high});
    return {-up(-lo), up(hi)};
}

using Axis = std::array<Range, 3>;
using Frame = std::array<Axis, 3>;

inline Range project(const Axis& n, const Axis& v) noexcept {
    return n[0] * v[0] + n[1] * v[1] + n[2] * v[2];
}

inline Frame frame(Quat q) noexcept {
    // Two binary32 factors multiply exactly in binary64. Bound the
    // normalising division as well as the sums in the rotation matrix.
    const f64 x = static_cast<f64>(q.x), y = static_cast<f64>(q.y), z = static_cast<f64>(q.z),
              w = static_cast<f64>(q.w);
    const Range xx = x*x, yy = y*y, zz = z*z, xy = x*y, xz = x*z, yz = y*z;
    const Range norm = xx + yy + zz + w*w;
    const Range k = norm.low == 1 && norm.high == 1 ? Range{2}
        : Range{-up(-2 / norm.high), up(2 / norm.low)};
    return {{{1 - k*(yy + zz), k*(xy + z*w), k*(xz - y*w)},
             {k*(xy - z*w), 1 - k*(xx + zz), k*(yz + x*w)},
             {k*(xz + y*w), k*(yz - x*w), 1 - k*(xx + yy)}}};
}

inline Axis column(Vec3 c) noexcept { return {static_cast<f64>(c.x), static_cast<f64>(c.y), static_cast<f64>(c.z)}; }

inline f64 radius(const Axis& n, const Frame& axes, Vec3 e) noexcept {
    const Range x = project(n, axes[0]).magnitude();
    const Range y = project(n, axes[1]).magnitude();
    const Range z = project(n, axes[2]).magnitude();
    return (x * static_cast<f64>(e.x) + y * static_cast<f64>(e.y) + z * static_cast<f64>(e.z)).high;
}

inline Vec3 extents(const Mat3x4& m, const Obb& b, Vec3 centre, Quat rotation) noexcept {
    const auto source = frame(b.rotation), target = frame(rotation);
    const auto& [x, y, z, t] = m.columns;
    const auto offset = [&](f32 a, f32 d, f32 g, f32 shift, f32 rounded) {
        const auto p = b.centre_m;
        const auto w = [](f32 v) { return static_cast<f64>(v); };
        return Range{w(a) * w(p.x)} + w(d) * w(p.y) + w(g) * w(p.z) + w(shift) - w(rounded);
    };
    const Axis delta{offset(x.x, y.x, z.x, t.x, centre.x),
                     offset(x.y, y.y, z.y, t.y, centre.y),
                     offset(x.z, y.z, z.z, t.z, centre.z)};
    const auto extent = [&](const Axis& n) {
        // On each stored axis n the exact support about the rounded centre
        // is |n·delta| + sum_i e_i |(M^T n)·axis_i|. Thus the 2^-21 tests
        // choose a frame only; no residual shear or scale is discarded.
        const Axis local{project(n, column(x)), project(n, column(y)), project(n, column(z))};
        return upper(add_up(project(n, delta).magnitude(), radius(local, source, b.half_extents_m)));
    };
    return {extent(target[0]), extent(target[1]), extent(target[2])};
}

}
