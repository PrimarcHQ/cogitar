#include "cogitar/math/geometry.hpp"

#include "batch.hpp"
#include "cogitar/base/assert.hpp"
#include "cogitar/math/bvh.hpp"
#include "cogitar/math/world_position.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <span>
#include <utility>

namespace hx::math {
namespace {

constexpr f32 infinity = std::numeric_limits<f32>::infinity();
constexpr f64 f32_max = static_cast<f64>(std::numeric_limits<f32>::max());
constexpr f64 unit_squared_tolerance = 1.0e-6;

bool all_le(Vec3 a, Vec3 b) noexcept {
    return a.x <= b.x && a.y <= b.y && a.z <= b.z;
}

void check(const Aabb& box) noexcept {
    HX_CHECK(is_finite(box.min_m));
    HX_CHECK(is_finite(box.max_m));
    HX_CHECK(all_le(box.min_m, box.max_m));
}

void check(const Sphere& sphere) noexcept {
    HX_CHECK(is_finite(sphere.centre_m));
    HX_CHECK(std::isfinite(sphere.radius_m));
    HX_CHECK(sphere.radius_m >= 0.0f);
}

bool is_unit_f32(Vec3 direction) noexcept {
    return std::fabs(length_squared(widen(direction)) - 1.0) <= unit_squared_tolerance;
}

void check(const Plane& plane) noexcept {
    HX_CHECK(std::isfinite(plane.distance_m));
    HX_CHECK(is_unit_f32(plane.normal));
}

void check(const Ray& ray) noexcept {
    HX_CHECK(is_finite(ray.origin_m));
    HX_CHECK(is_unit_f32(ray.unit_direction));
}

f64 signed_distance_m(const Plane& plane, Vec3 point_m) noexcept {
    return dot(widen(plane.normal), widen(point_m)) + static_cast<f64>(plane.distance_m);
}

PlaneSide side(f64 low_m, f64 high_m) noexcept {
    if (high_m < 0.0) return PlaneSide::back;
    if (low_m > 0.0) return PlaneSide::front;
    return PlaneSide::straddling;
}

struct WideBounds {
    Vec3d min_m;
    Vec3d max_m;
};

PlaneSide classify_bound(const Plane& plane, const WideBounds& box) noexcept {
    // Reuse the widened coordinates across all faces without changing the dot-product order.
    const Vec3d normal = widen(plane.normal);
    const f64 distance_m = static_cast<f64>(plane.distance_m);
    const bool positive_x = normal.x >= 0.0;
    const bool positive_y = normal.y >= 0.0;
    const bool positive_z = normal.z >= 0.0;
    const Vec3d high{positive_x ? box.max_m.x : box.min_m.x,
                     positive_y ? box.max_m.y : box.min_m.y,
                     positive_z ? box.max_m.z : box.min_m.z};
    const Vec3d low{positive_x ? box.min_m.x : box.max_m.x,
                    positive_y ? box.min_m.y : box.max_m.y,
                    positive_z ? box.min_m.z : box.max_m.z};
    return side(dot(normal, low) + distance_m, dot(normal, high) + distance_m);
}

PlaneSide classify_bound(const Plane& plane, const Sphere& sphere) noexcept {
    const f64 centre_m = signed_distance_m(plane, sphere.centre_m);
    const f64 radius_m = static_cast<f64>(sphere.radius_m);
    return side(centre_m - radius_m, centre_m + radius_m);
}

template <class Bound>
FrustumRelation classify_bound(std::span<const Plane, 6> planes, const Bound& bound) noexcept {
    FrustumRelation result = FrustumRelation::inside;
    for (const Plane& plane : planes) {
        const PlaneSide relation = classify_bound(plane, bound);
        if (relation == PlaneSide::back) return FrustumRelation::outside;
        if (relation == PlaneSide::straddling) result = FrustumRelation::intersecting;
    }
    return result;
}

using Row = std::array<f64, 4>;
using Rows = std::array<Row, 4>;

bool has_world_interior(Rows rows) noexcept {
    // Solve for the clip centre's world homogeneous coordinates while testing the rank.
    Row centre{0.0, 0.0, 0.5, 1.0};
    for (usize col = 0; col < rows.size(); ++col) {
        usize pivot = col;
        for (usize row = col + 1; row < rows.size(); ++row) {
            if (std::fabs(rows[row][col]) > std::fabs(rows[pivot][col])) pivot = row;
        }
        if (rows[pivot][col] == 0.0) return false;
        std::swap(rows[col], rows[pivot]);
        std::swap(centre[col], centre[pivot]);
        for (usize row = col + 1; row < rows.size(); ++row) {
            const f64 scale = rows[row][col] / rows[col][col];
            centre[row] -= scale * centre[col];
            for (usize i = col + 1; i < rows.size(); ++i) {
                rows[row][i] -= scale * rows[col][i];
            }
        }
    }
    const f64 world_w = centre.back() / rows.back().back();
    return std::isfinite(world_w) && world_w > 0.0;
}

Row clip_plane(const Row& w, const Row& axis, f64 sign) noexcept {
    return {w[0] + sign * axis[0], w[1] + sign * axis[1],
            w[2] + sign * axis[2], w[3] + sign * axis[3]};
}

std::optional<Plane> normalize_plane(const Row& row) noexcept {
    const Vec3d normal{row[0], row[1], row[2]};
    const f64 length_normal = std::sqrt(length_squared(normal));
    if (length_normal == 0.0) return std::nullopt;
    const f64 distance_m = row[3] / length_normal;
    if (std::fabs(distance_m) > f32_max) return std::nullopt;
    const Plane plane{{static_cast<f32>(normal.x / length_normal),
                       static_cast<f32>(normal.y / length_normal),
                       static_cast<f32>(normal.z / length_normal)},
                      static_cast<f32>(distance_m)};
    HX_ASSERT(is_unit_f32(plane.normal));
    return plane;
}

struct Interval {
    f64 low_m;
    f64 high_m;
};

bool clip_slab(Interval& interval, f64 origin_m, f64 direction, f64 low_m, f64 high_m) noexcept {
    if (direction == 0.0) return low_m <= origin_m && origin_m <= high_m;

    // Direct division avoids overflowing a reciprocal before multiplying by a zero offset.
    const f64 first_m = (low_m - origin_m) / direction;
    const f64 second_m = (high_m - origin_m) / direction;
    interval.low_m = std::max(interval.low_m, std::min(first_m, second_m));
    interval.high_m = std::min(interval.high_m, std::max(first_m, second_m));
    return interval.low_m <= interval.high_m;
}

f32 hit_distance(f64 distance_m) noexcept {
    HX_ASSERT(distance_m >= 0.0);
    if (distance_m == 0.0) return 0.0f;
    return distance_m > f32_max ? infinity : static_cast<f32>(distance_m);
}

f32 outward_bound(f64 bound_m, bool is_lower) noexcept {
    HX_CHECK(std::fabs(bound_m) <= f32_max);
    const f32 rounded_m = static_cast<f32>(bound_m);
    const f64 widened_m = static_cast<f64>(rounded_m);
    if (is_lower && widened_m > bound_m) return std::nextafter(rounded_m, -infinity);
    if (!is_lower && widened_m < bound_m) return std::nextafter(rounded_m, infinity);
    return rounded_m;
}

Interval transform_axis(const Row& row, const Aabb& box) noexcept {
    const std::array min_m{static_cast<f64>(box.min_m.x), static_cast<f64>(box.min_m.y),
                           static_cast<f64>(box.min_m.z)};
    const std::array max_m{static_cast<f64>(box.max_m.x), static_cast<f64>(box.max_m.y),
                           static_cast<f64>(box.max_m.z)};
    Interval result{};
    for (usize axis = 0; axis < min_m.size(); ++axis) {
        const f64 first_m = row[axis] * min_m[axis];
        const f64 second_m = row[axis] * max_m[axis];
        result.low_m += std::min(first_m, second_m);
        result.high_m += std::max(first_m, second_m);
    }
    return {result.low_m + row[3], result.high_m + row[3]};
}

}

std::optional<Frustum> Frustum::from_view_projection(const Mat4x4& clip_from_world,
                                                     ClipConvention convention) noexcept {
    HX_CHECK(convention == ClipConvention::vulkan || convention == ClipConvention::metal);
    for (const Vec4 column : clip_from_world.columns) {
        if (!is_finite(column)) return std::nullopt;
    }
    Rows rows{};
    for (u32 row = 0; row < rows.size(); ++row) {
        for (u32 column = 0; column < rows[row].size(); ++column) {
            rows[row][column] = static_cast<f64>(element(clip_from_world, row, column));
        }
    }
    if (!has_world_interior(rows)) return std::nullopt;
    const Row& w = rows[3];
    // The bottom face is at positive NDC Y in Vulkan. Near maps to w in both conventions.
    const f64 bottom_sign = convention == ClipConvention::vulkan ? -1.0 : 1.0;
    const Rows sides{clip_plane(w, rows[0], 1.0), clip_plane(w, rows[0], -1.0),
                     clip_plane(w, rows[1], bottom_sign), clip_plane(w, rows[1], -bottom_sign)};
    const Row near = clip_plane(w, rows[2], -1.0);
    const Row& far = rows[2];
    const std::array equations{sides[0], sides[1], sides[2], sides[3], near, far};
    std::array<Plane, 6> planes{};
    for (usize i = 0; i < planes.size(); ++i) {
        const Row& row = equations[i];
        if (i == planes.size() - 1 && row[0] == 0.0 && row[1] == 0.0 && row[2] == 0.0 &&
            row[3] > 0.0) {
            planes[i] = {{0, 0, 1}, infinity};
        } else {
            const auto plane = normalize_plane(row);
            if (!plane) return std::nullopt;
            planes[i] = *plane;
        }
    }
    return Frustum{planes};
}

bool contains(const Aabb& box, Vec3 point_m) noexcept {
    check(box);
    HX_CHECK(is_finite(point_m));
    return all_le(box.min_m, point_m) && all_le(point_m, box.max_m);
}

bool contains(const Sphere& sphere, Vec3 point_m) noexcept {
    check(sphere);
    HX_CHECK(is_finite(point_m));
    const f64 radius_m = static_cast<f64>(sphere.radius_m);
    return length_squared(widen(point_m) - widen(sphere.centre_m)) <= radius_m * radius_m;
}

bool contains(const Frustum& frustum, Vec3 point_m) noexcept {
    HX_CHECK(is_finite(point_m));
    for (const Plane& plane : frustum.planes()) {
        if (signed_distance_m(plane, point_m) < 0.0) return false;
    }
    return true;
}

bool overlaps(const Aabb& a, const Aabb& b) noexcept {
    check(a);
    check(b);
    return all_le(a.min_m, b.max_m) && all_le(b.min_m, a.max_m);
}

bool overlaps(const Sphere& a, const Sphere& b) noexcept {
    check(a);
    check(b);
    const f64 sum_m = static_cast<f64>(a.radius_m) + static_cast<f64>(b.radius_m);
    return length_squared(widen(a.centre_m) - widen(b.centre_m)) <= sum_m * sum_m;
}

bool overlaps(const Aabb& box, const Sphere& sphere) noexcept {
    check(box);
    check(sphere);
    const Vec3 closest_m = max(box.min_m, min(box.max_m, sphere.centre_m));
    const f64 radius_m = static_cast<f64>(sphere.radius_m);
    return length_squared(widen(closest_m) - widen(sphere.centre_m)) <= radius_m * radius_m;
}

PlaneSide classify(const Plane& plane, const Aabb& box) noexcept {
    check(plane);
    check(box);
    return classify_bound(plane, WideBounds{widen(box.min_m), widen(box.max_m)});
}

PlaneSide classify(const Plane& plane, const Sphere& sphere) noexcept {
    check(plane);
    check(sphere);
    return classify_bound(plane, sphere);
}

FrustumRelation classify(const Frustum& frustum, const Aabb& box) noexcept {
    check(box);
    return classify_bound(frustum.planes(), WideBounds{widen(box.min_m), widen(box.max_m)});
}

FrustumRelation classify(const Frustum& frustum, const Sphere& sphere) noexcept {
    check(sphere);
    return classify_bound(frustum.planes(), sphere);
}

namespace detail {

bool narrow_frustum(const Frustum& frustum, const Aabb& box_m, u32& planes) noexcept {
    const WideBounds box{widen(box_m.min_m), widen(box_m.max_m)};
    for (u32 pending = planes; pending; pending &= pending - 1) {
        const auto index = std::countr_zero(pending);
        const PlaneSide relation = classify_bound(frustum.planes()[index], box);
        if (relation == PlaneSide::back) return false;
        // Enclosure makes the low support distance monotone, including after rounding.
        // Contact is straddling, so a child on the plane still gets tested.
        if (relation == PlaneSide::front) planes &= ~(1u << index);
    }
    return true;
}

FrustumRelation classify_planes(std::span<const Plane, 6> planes, const Sphere& sphere) noexcept {
    return classify_bound(planes, sphere);
}

FrustumRelation classify_planes(std::span<const Plane, 6> planes, const Aabb& box) noexcept {
    return classify_bound(planes, WideBounds{widen(box.min_m), widen(box.max_m)});
}

}

std::optional<f32> ray_hit_distance_m(const Ray& ray, const Aabb& box) noexcept {
    check(ray);
    check(box);
    const Vec3d origin_m = widen(ray.origin_m);
    const Vec3d direction = widen(ray.unit_direction);
    const Vec3d low_m = widen(box.min_m);
    const Vec3d high_m = widen(box.max_m);
    Interval hit{0.0, std::numeric_limits<f64>::infinity()};
    if (clip_slab(hit, origin_m.x, direction.x, low_m.x, high_m.x) &&
        clip_slab(hit, origin_m.y, direction.y, low_m.y, high_m.y) &&
        clip_slab(hit, origin_m.z, direction.z, low_m.z, high_m.z)) {
        return hit_distance(hit.low_m);
    }
    return std::nullopt;
}

std::optional<f32> ray_hit_distance_m(const Ray& ray, const Sphere& sphere) noexcept {
    check(ray);
    check(sphere);
    const Vec3d offset_m = widen(ray.origin_m) - widen(sphere.centre_m);
    const Vec3d direction = widen(ray.unit_direction);
    const f64 radius_m = static_cast<f64>(sphere.radius_m);
    const f64 radius_squared_m2 = radius_m * radius_m;
    const f64 outside_m2 = length_squared(offset_m) - radius_squared_m2;
    if (outside_m2 <= 0.0) return 0.0f;
    const f64 approach_m = -dot(offset_m, direction);
    if (approach_m <= 0.0) return std::nullopt;
    // The perpendicular distance avoids subtracting two large along-ray terms near tangency.
    const f64 discriminant_m2 =
        length_squared(direction) * radius_squared_m2 - length_squared(cross(offset_m, direction));
    if (discriminant_m2 < 0.0) return std::nullopt;
    // The smaller root comes from the product of the roots, without subtractive cancellation.
    return hit_distance(outside_m2 / (approach_m + std::sqrt(discriminant_m2)));
}

std::optional<f32> ray_hit_distance_m(const Ray& ray, const Plane& plane) noexcept {
    check(ray);
    check(plane);
    const f64 distance_m = signed_distance_m(plane, ray.origin_m);
    if (distance_m == 0.0) return 0.0f;
    const f64 slope = dot(widen(plane.normal), widen(ray.unit_direction));
    if (slope == 0.0) return std::nullopt;
    const f64 hit_m = -distance_m / slope;
    if (hit_m < 0.0) return std::nullopt;
    return hit_distance(hit_m);
}

Aabb transform_aabb(const Mat3x4& target_from_source, const Aabb& box) noexcept {
    check(box);
    for (const Vec3 column : target_from_source.columns) {
        HX_CHECK(is_finite(column));
    }
    const Vec3d x = widen(target_from_source.columns[0]);
    const Vec3d y = widen(target_from_source.columns[1]);
    const Vec3d z = widen(target_from_source.columns[2]);
    const Vec3d translation_m = widen(target_from_source.columns[3]);
    const Interval first = transform_axis({x.x, y.x, z.x, translation_m.x}, box);
    const Interval second = transform_axis({x.y, y.y, z.y, translation_m.y}, box);
    const Interval third = transform_axis({x.z, y.z, z.z, translation_m.z}, box);
    const Aabb result{{outward_bound(first.low_m, true), outward_bound(second.low_m, true),
                       outward_bound(third.low_m, true)},
                      {outward_bound(first.high_m, false), outward_bound(second.high_m, false),
                       outward_bound(third.high_m, false)}};
    HX_ASSERT(all_le(result.min_m, result.max_m));
    return result;
}

}
