#pragma once

#include "cogitar/math/geometry.hpp"
#include "cogitar/math/transform.hpp"

namespace hx::math {

// Closed bounds in metres. Inputs must be finite, half extents non-negative
// and the box-to-world quaternion unit within unit_quat_tolerance.
struct Obb {
    Vec3 centre_m;
    Vec3 half_extents_m;
    Quat rotation;
};

static_assert(sizeof(Obb) == 40);

[[nodiscard]] Obb obb_from_aabb(const Aabb& local_box, const Transform& world_from_local) noexcept;
// Bits 0, 1 and 2 select the positive local X, Y and Z faces respectively.
[[nodiscard]] std::array<Vec3, 8> corners(const Obb&) noexcept;
[[nodiscard]] Aabb enclosing_aabb(const Obb&) noexcept;
[[nodiscard]] bool contains(const Obb&, Vec3 point_m) noexcept;
[[nodiscard]] bool overlaps(const Obb&, const Obb&) noexcept;
[[nodiscard]] bool overlaps(const Aabb&, const Obb&) noexcept;
[[nodiscard]] bool overlaps(const Obb&, const Sphere&) noexcept;
[[nodiscard]] PlaneSide classify(const Plane&, const Obb&) noexcept;
[[nodiscard]] FrustumRelation classify(const Frustum&, const Obb&) noexcept;
[[nodiscard]] std::optional<f32> ray_hit_distance_m(const Ray&, const Obb&) noexcept;
// Sheared boxes are refit in the target axes rather than discarding shear.
[[nodiscard]] Obb transform_obb(const Mat3x4& target_from_source, const Obb&) noexcept;

}
