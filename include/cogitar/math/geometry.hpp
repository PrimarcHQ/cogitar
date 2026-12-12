#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/mat3x4.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vec.hpp"

#include <array>
#include <optional>

namespace hx::math {

// Coordinates are right-handed, +Y up, in metres. All inputs must be finite unless noted.
// Bounds are closed: touching counts, and a zero-width axis or a zero radius is valid.
// Queries trap on inverted box axes, negative radii, and non-unit normals or ray directions
// (squared length must be within 1e-6 of one, allowing for f32 normalization).
struct Aabb {
    Vec3 min_m;
    Vec3 max_m;
};

struct Sphere {
    Vec3 centre_m;
    f32 radius_m;
};

struct Plane {
    // Dot(normal, point_m) + distance_m is positive in front of the plane.
    Vec3 normal;
    f32 distance_m;
};

static_assert(sizeof(Plane) == 16);

class Frustum {
public:
    // The input is clip-from-world, with column vectors and reversed depth
    // 0 <= z_clip <= w_clip. Returns nullopt for non-finite input, singular projection,
    // a clip centre with no positive world homogeneous w, or unrepresentable planes.
    [[nodiscard]] static std::optional<Frustum> from_view_projection(
        const Mat4x4& clip_from_world, ClipConvention convention = ClipConvention::vulkan) noexcept;

    // Left, right, bottom, top, near, far. Normals point inward. The infinite-far sentinel
    // {{0, 0, 1}, +infinity} accepts every finite point in frustum queries only.
    // Passing it to classify(Plane, ...) or ray_hit_distance_m(Ray, Plane) traps.
    [[nodiscard]] const std::array<Plane, 6>& planes() const noexcept { return planes_; }

private:
    explicit Frustum(const std::array<Plane, 6>& planes) noexcept : planes_(planes) {}

    std::array<Plane, 6> planes_;
};

struct Ray {
    Vec3 origin_m;
    Vec3 unit_direction;
};

enum class PlaneSide : u8 { front, back, straddling };
enum class FrustumRelation : u8 { outside, intersecting, inside };

[[nodiscard]] bool contains(const Aabb& box, Vec3 point_m) noexcept;
[[nodiscard]] bool contains(const Sphere& sphere, Vec3 point_m) noexcept;
[[nodiscard]] bool contains(const Frustum& frustum, Vec3 point_m) noexcept;

[[nodiscard]] bool overlaps(const Aabb& a, const Aabb& b) noexcept;
[[nodiscard]] bool overlaps(const Sphere& a, const Sphere& b) noexcept;
[[nodiscard]] bool overlaps(const Aabb& box, const Sphere& sphere) noexcept;

// Contact belongs to straddling, including a bound wholly on the plane.
[[nodiscard]] PlaneSide classify(const Plane& plane, const Aabb& box) noexcept;
[[nodiscard]] PlaneSide classify(const Plane& plane, const Sphere& sphere) noexcept;

// Culling uses the stored f32 planes, not the exact clip volume. Plane rounding can change the
// classification near a clip face. Relative to the stored planes, outside means a separating
// face and inside means strict containment. Intersecting includes contact and disjoint bounds
// that no single face rejects.
[[nodiscard]] FrustumRelation classify(const Frustum& frustum, const Aabb& box) noexcept;
[[nodiscard]] FrustumRelation classify(const Frustum& frustum, const Sphere& sphere) noexcept;

// First non-negative hit distance in metres, or nullopt on a miss. Origins on or inside a
// solid hit at zero; coplanar rays hit at zero too. Distances above f32 range return +infinity.
// A parallel slab (direction +0 or -0) accepts the origin between its closed endpoints and
// leaves the interval unchanged, equivalent to [-infinity, +infinity] without 0 * infinity.
[[nodiscard]] std::optional<f32> ray_hit_distance_m(const Ray& ray, const Aabb& box) noexcept;
[[nodiscard]] std::optional<f32> ray_hit_distance_m(const Ray& ray, const Sphere& sphere) noexcept;
[[nodiscard]] std::optional<f32> ray_hit_distance_m(const Ray& ray, const Plane& plane) noexcept;

// Arvo's interval transform includes shear, reflection and collapsed axes.
// Traps if the computed bounds are outside the finite f32 range.
[[nodiscard]] Aabb transform_aabb(const Mat3x4& target_from_source, const Aabb& box) noexcept;

}
