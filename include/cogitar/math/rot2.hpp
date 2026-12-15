#pragma once

#include "cogitar/math/vecd.hpp"

namespace hx::math {

[[nodiscard]] constexpr Vec2 left_perp(Vec2 v) noexcept { return {-v.y, v.x}; }
[[nodiscard]] constexpr Vec2 right_perp(Vec2 v) noexcept { return {v.y, -v.x}; }
[[nodiscard]] constexpr f32 cross(Vec2 a, Vec2 b) noexcept { return a.x * b.y - a.y * b.x; }
[[nodiscard]] constexpr Vec2 cross(Vec2 v, f32 z) noexcept { return right_perp(v) * z; }
[[nodiscard]] constexpr Vec2 cross(f32 z, Vec2 v) noexcept { return left_perp(v) * z; }

// Unit complex number; positive angles turn +X toward +Y.
struct Rot2 {
    f32 c = 1;
    f32 s = 0;
    friend constexpr bool operator==(Rot2, Rot2) noexcept = default;
};

static_assert(sizeof(Rot2) == 8);

[[nodiscard]] Rot2 rot2_from_angle(f32 angle_rad) noexcept;
[[nodiscard]] Rot2 integrate(Rot2 q, f32 delta_rad) noexcept;
// Signed target minus reference, wrapped to [-pi, pi] radians.
[[nodiscard]] f32 relative_angle(Rot2 target, Rot2 reference) noexcept;
// At the undefined midpoint of opposite directions choose the positive quarter turn.
[[nodiscard]] Rot2 nlerp(Rot2 a, Rot2 b, f32 t) noexcept;

[[nodiscard]] constexpr Rot2 inverse(Rot2 q) noexcept { return {q.c, -q.s}; }

[[nodiscard]] constexpr Vec2 rotate(Rot2 q, Vec2 v) noexcept {
    return v * q.c + left_perp(v) * q.s;
}

[[nodiscard]] constexpr Vec2 inv_rotate(Rot2 q, Vec2 v) noexcept {
    return rotate(inverse(q), v);
}

// Composition does not renormalize; repeated products can drift from unit length.
[[nodiscard]] constexpr Rot2 mul(Rot2 a, Rot2 b) noexcept {
    const Vec2 v = rotate(a, {b.c, b.s});
    return {v.x, v.y};
}

[[nodiscard]] constexpr Rot2 inv_mul(Rot2 a, Rot2 b) noexcept {
    return mul(inverse(a), b);
}

struct Transform2 {
    Vec2 translation_m{};
    Rot2 rotation{};
};

// Only world positions need the extra range and precision; local rotations stay f32.
struct Transform2d {
    Vec2d translation_m{};
    Rot2 rotation{};
};

[[nodiscard]] constexpr Vec2 transform_point(Transform2 pose, Vec2 local_m) noexcept {
    return pose.translation_m + rotate(pose.rotation, local_m);
}

[[nodiscard]] constexpr Vec2 inv_transform_point(Transform2 pose, Vec2 world_m) noexcept {
    return inv_rotate(pose.rotation, world_m - pose.translation_m);
}

// Relative frames stay binary32; never narrow a world coordinate before subtraction.
[[nodiscard]] constexpr Vec2d transform_point(Transform2d pose, Vec2 local_m) noexcept {
    return pose.translation_m + to_f64(rotate(pose.rotation, local_m));
}

[[nodiscard]] constexpr Vec2 inv_transform_point(Transform2d pose, Vec2d world_m) noexcept {
    return inv_rotate(pose.rotation, to_f32(world_m - pose.translation_m));
}

// Closed bounds, including zero-width axes.
struct Aabb2 {
    Vec2 min_m;
    Vec2 max_m;
};

namespace detail {
constexpr void check_bounds(Aabb2 box) noexcept {
    HX_ASSERT(box.min_m.x <= box.max_m.x && box.min_m.y <= box.max_m.y);
}
}

[[nodiscard]] constexpr Aabb2 aabb_union(Aabb2 a, Aabb2 b) noexcept {
    detail::check_bounds(a);
    detail::check_bounds(b);
    return {min(a.min_m, b.min_m), max(a.max_m, b.max_m)};
}

[[nodiscard]] constexpr bool overlaps(Aabb2 a, Aabb2 b) noexcept {
    detail::check_bounds(a);
    detail::check_bounds(b);
    return a.min_m.x <= b.max_m.x && b.min_m.x <= a.max_m.x &&
           a.min_m.y <= b.max_m.y && b.min_m.y <= a.max_m.y;
}

[[nodiscard]] constexpr bool contains(Aabb2 box, Vec2 point_m) noexcept {
    detail::check_bounds(box);
    return box.min_m.x <= point_m.x && point_m.x <= box.max_m.x &&
           box.min_m.y <= point_m.y && point_m.y <= box.max_m.y;
}

[[nodiscard]] constexpr bool contains(Aabb2 outer, Aabb2 inner) noexcept {
    detail::check_bounds(inner);
    return contains(outer, inner.min_m) && contains(outer, inner.max_m);
}

[[nodiscard]] constexpr f32 perimeter(Aabb2 box) noexcept {
    detail::check_bounds(box);
    const Vec2 size_m = box.max_m - box.min_m;
    return 2 * (size_m.x + size_m.y);
}

}
