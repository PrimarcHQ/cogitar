#include "cogitar/math/geometry.hpp"
#include "cogitar/math/projection.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

using namespace hx;
using namespace hx::math;

namespace {

using Point = std::array<f64, 3>;
using ClipPoint = std::array<f64, 4>;

constexpr Mat4x4 projection{{{1, 0, 0, 0}, {0, -2, 0, 0},
                             {0, 0, 0.5f, -1}, {0, 0, 3, 0}}};

Point coordinates(Vec3 p) {
    return {static_cast<f64>(p.x), static_cast<f64>(p.y), static_cast<f64>(p.z)};
}

Point corner(const Aabb& box, u32 mask) {
    return {static_cast<f64>(mask & 1u ? box.max_m.x : box.min_m.x),
            static_cast<f64>(mask & 2u ? box.max_m.y : box.min_m.y),
            static_cast<f64>(mask & 4u ? box.max_m.z : box.min_m.z)};
}

struct Extents {
    Point low_m;
    Point high_m;
};

Extents transformed_corner_extents(const Mat3x4& matrix, const Aabb& box) {
    const auto column = [&](usize i) { return coordinates(matrix.columns[i]); };
    constexpr f64 infinity = std::numeric_limits<f64>::infinity();
    Point low{infinity, infinity, infinity};
    Point high{-infinity, -infinity, -infinity};
    for (u32 mask = 0; mask < 8; ++mask) {
        const Point p = corner(box, mask);
        for (usize axis = 0; axis < p.size(); ++axis) {
            const f64 value = p[0] * column(0)[axis] + p[1] * column(1)[axis] +
                              p[2] * column(2)[axis] + column(3)[axis];
            low[axis] = std::min(low[axis], value);
            high[axis] = std::max(high[axis], value);
        }
    }
    return {low, high};
}

Aabb transformed_corners(const Mat3x4& matrix, const Aabb& box) {
    const auto [low, high] = transformed_corner_extents(matrix, box);
    return {{static_cast<f32>(low[0]), static_cast<f32>(low[1]), static_cast<f32>(low[2])},
            {static_cast<f32>(high[0]), static_cast<f32>(high[1]), static_cast<f32>(high[2])}};
}

FrustumRelation cull_corners(const Aabb& box, const auto& to_clip) {
    std::array<u32, 6> outside{};
    std::array<u32, 6> on_face{};
    for (u32 mask = 0; mask < 8; ++mask) {
        const auto [x_clip, y_clip, z_clip, w_clip] = to_clip(corner(box, mask));
        const std::array left{-w_clip, x_clip, -w_clip, y_clip, z_clip, 0.0};
        const std::array right{x_clip, w_clip, y_clip, w_clip, w_clip, z_clip};
        for (usize i = 0; i < outside.size(); ++i) {
            outside[i] += left[i] > right[i];
            on_face[i] += left[i] == right[i];
        }
    }
    if (std::ranges::find(outside, 8u) != outside.end()) return FrustumRelation::outside;
    for (usize i = 0; i < outside.size(); ++i) {
        if (outside[i] + on_face[i] != 0) return FrustumRelation::intersecting;
    }
    return FrustumRelation::inside;
}

ClipPoint finite_clip(const Point& p) {
    return {p[0], -2.0 * p[1], 0.5 * p[2] + 3.0, -p[2]};
}

std::optional<f64> ray_faces(const Aabb& box, const Ray& ray) {
    const Point low = coordinates(box.min_m);
    const Point high = coordinates(box.max_m);
    const Point origin = coordinates(ray.origin_m);
    const Point direction = coordinates(ray.unit_direction);
    const auto within = [&](usize axis, f64 value, f64 slop) {
        return low[axis] - slop <= value && value <= high[axis] + slop;
    };
    if (within(0, origin[0], 0) && within(1, origin[1], 0) && within(2, origin[2], 0)) {
        return 0.0;
    }
    // Only the reconstructed coordinates need slop for f64 division followed by multiplication.
    constexpr f64 reconstruction_slop_m = 0x1p-39;
    f64 first_m = std::numeric_limits<f64>::infinity();
    for (usize axis = 0; axis < origin.size(); ++axis) {
        if (direction[axis] == 0.0) continue;
        const usize j = (axis + 1) % origin.size();
        const usize k = (axis + 2) % origin.size();
        for (f64 face_m : {low[axis], high[axis]}) {
            const f64 t_m = (face_m - origin[axis]) / direction[axis];
            if (t_m >= 0.0 && within(j, origin[j] + t_m * direction[j], reconstruction_slop_m) &&
                within(k, origin[k] + t_m * direction[k], reconstruction_slop_m)) {
                first_m = std::min(first_m, t_m);
            }
        }
    }
    if (!std::isfinite(first_m)) return std::nullopt;
    return first_m == 0.0 ? 0.0 : first_m;
}

std::optional<f64> ray_quadratic(const Sphere& sphere, const Ray& ray) {
    f64 a = 0;
    f64 b = 0;
    const f64 radius_m = static_cast<f64>(sphere.radius_m);
    f64 c = -radius_m * radius_m;
    const Point start = coordinates(ray.origin_m);
    const Point centre = coordinates(sphere.centre_m);
    const Point direction = coordinates(ray.unit_direction);
    for (usize axis = 0; axis < start.size(); ++axis) {
        const f64 offset_m = start[axis] - centre[axis];
        a += direction[axis] * direction[axis];
        b += 2.0 * direction[axis] * offset_m;
        c += offset_m * offset_m;
    }
    if (c <= 0.0) return 0.0;
    const f64 discriminant = b * b - 4.0 * a * c;
    if (discriminant < 0) return std::nullopt;
    const f64 hit_m = (-b - std::sqrt(discriminant)) / (2.0 * a);
    if (hit_m < 0.0) return std::nullopt;
    return hit_m == 0.0 ? 0.0 : hit_m;
}

struct Digest {
    u64 value = 14695981039346656037ull;

    void add(u32 word) {
        for (u32 shift = 0; shift < 32; shift += 8) {
            value = (value ^ ((word >> shift) & 0xffu)) * 1099511628211ull;
        }
    }

    void add(Vec3 v) {
        add(std::bit_cast<u32>(v.x));
        add(std::bit_cast<u32>(v.y));
        add(std::bit_cast<u32>(v.z));
    }

    void add(std::optional<f32> hit_m) {
        add(hit_m.has_value() ? std::bit_cast<u32>(*hit_m) : 0xffffffffu);
    }
};

}

TEST_CASE("geometry_random_queries_match_corner_face_and_quadratic_f64_oracles") {
    test::MathRandom rng(0xf0ce7a1u);
    const auto sample = [&] { return static_cast<f32>(rng.next_u32() % 129u) / 16.0f - 4.0f; };
    const auto point = [&] { return Vec3{sample(), sample(), sample()}; };
    const auto frustum = Frustum::from_view_projection(projection);
    REQUIRE(frustum.has_value());
    Digest actual;
    Digest expected;
    for (u32 index = 0; index < 4096; ++index) {
        CAPTURE(index);
        const Vec3 p = point();
        const Vec3 q = point();
        const Aabb box{min(p, q), max(p, q)};
        const Mat3x4 transform{{point(), point(), point(), point()}};
        const Aabb bounds = transform_aabb(transform, box);
        const Aabb reference = transformed_corners(transform, box);
        CHECK(bounds.min_m == reference.min_m);
        CHECK(bounds.max_m == reference.max_m);
        actual.add(bounds.min_m);
        actual.add(bounds.max_m);
        expected.add(reference.min_m);
        expected.add(reference.max_m);

        const auto relation = classify(*frustum, box);
        const auto reference_relation = cull_corners(box, finite_clip);
        CHECK(relation == reference_relation);
        actual.add(static_cast<u32>(relation));
        expected.add(static_cast<u32>(reference_relation));

        // Axis rays give a mix of exact hits and parallel misses, also without libm RNG variance.
        constexpr std::array axes{Vec3{1, 0, 0}, Vec3{-1, 0, 0}, Vec3{0, 1, 0},
                                  Vec3{0, -1, 0}, Vec3{0, 0, 1}, Vec3{0, 0, -1}};
        const Ray ray{point(), axes[rng.next_u32() % axes.size()]};
        const auto box_hit = ray_hit_distance_m(ray, box);
        const auto box_reference = ray_faces(box, ray).transform([](f64 v) {
            return static_cast<f32>(v);
        });
        CHECK(box_hit == box_reference);
        actual.add(box_hit);
        expected.add(box_reference);

        const Sphere sphere{point(), std::fabs(sample())};
        const auto sphere_hit = ray_hit_distance_m(ray, sphere);
        const auto sphere_reference = ray_quadratic(sphere, ray).transform([](f64 v) {
            return static_cast<f32>(v);
        });
        CHECK(sphere_hit == sphere_reference);
        actual.add(sphere_hit);
        expected.add(sphere_reference);

        const Ray oblique{ray.origin_m, {0.6f, 0.0f, -0.8f}};
        const auto oblique_box = ray_faces(box, oblique).transform([](f64 v) {
            return static_cast<f32>(v);
        });
        CHECK(ray_hit_distance_m(oblique, box) == oblique_box);
        const auto oblique_sphere = ray_quadratic(sphere, oblique).transform([](f64 v) {
            return static_cast<f32>(v);
        });
        CHECK(ray_hit_distance_m(oblique, sphere) == oblique_sphere);
    }
    // Pin the word stream of the independent f64 oracles, not a baseline from Cogitar.
    constexpr u64 replay_digest = 2566318935677394426ull;
    CHECK(actual.value == expected.value);
    CHECK(expected.value == replay_digest);
}

TEST_CASE("geometry_infinite_perspective_culling_matches_transformed_clip_corners") {
    constexpr f32 near_m = 0.75f;
    const Mat4x4 projection_infinite = perspective_reversed_z_infinite(1.2f, 1.4f, near_m);
    // The camera at (3, 2, 1) looks along world +X.
    constexpr Mat4x4 view{{{0, 0, -1, 0}, {0, 1, 0, 0}, {1, 0, 0, 0},
                           {-1, -2, 3, 1}}};
    const auto frustum = Frustum::from_view_projection(projection_infinite * view);
    REQUIRE(frustum.has_value());

    const auto to_clip = [&](const Point& p) -> ClipPoint {
        const f64 scale_x = static_cast<f64>(projection_infinite.columns[0].x);
        const f64 scale_y = static_cast<f64>(projection_infinite.columns[1].y);
        return {(p[2] - 1.0) * scale_x, (p[1] - 2.0) * scale_y,
                static_cast<f64>(near_m), p[0] - 3.0};
    };
    struct Case {
        Aabb bounds;
        FrustumRelation relation;
    };
    using enum FrustumRelation;
    // Keep corners away from the exact clip faces to isolate extraction from plane rounding.
    constexpr Case cases[]{
        {{{5, 1.75f, 0.75f}, {6, 2.25f, 1.25f}}, inside},
        {{{1024, 1.75f, 0.75f}, {2048, 2.25f, 1.25f}}, inside},
        {{{3.5f, 1.75f, 0.75f}, {4, 2.25f, 1.25f}}, intersecting},
        {{{5, 1.75f, 2.5f}, {5.5f, 2.25f, 4}}, intersecting},
        {{{-2, 1.75f, 0.75f}, {2, 2.25f, 1.25f}}, outside},
        {{{5, 1.75f, 4}, {5.5f, 2.25f, 5}}, outside},
        {{{5, 1.75f, -3}, {5.5f, 2.25f, -2}}, outside},
        {{{5, 3.875f, 0.75f}, {5.5f, 4.5f, 1.25f}}, outside},
        {{{5, -0.5f, 0.75f}, {5.5f, 0.125f, 1.25f}}, outside},
    };
    for (const Case& entry : cases) {
        const auto reference = cull_corners(entry.bounds, to_clip);
        CHECK(reference == entry.relation);
        CHECK(classify(*frustum, entry.bounds) == reference);
    }
}

TEST_CASE("geometry_transform_rounds_decimal_corner_extrema_outward_and_no_further") {
    constexpr Aabb source{{-1.1f, -0.7f, 0.3f}, {0.9f, 1.3f, 2.1f}};
    constexpr Mat3x4 transform{{{-0.9f, 0.2f, 0.3f}, {0.7f, 1.1f, -0.2f},
                                 {0.3f, -0.4f, 0.6f}, {0.2f, 0.3f, -0.1f}}};
    const auto [expected_low_m, expected_high_m] = transformed_corner_extents(transform, source);
    const Aabb result = transform_aabb(transform, source);
    const Point low_m = coordinates(result.min_m);
    const Point high_m = coordinates(result.max_m);
    constexpr f32 infinity = std::numeric_limits<f32>::infinity();
    // When f32 rounding clips inward, the test must still prove the outward-bound result is tight.
    bool nearest_low_would_clip = false;
    bool nearest_high_would_clip = false;
    for (usize axis = 0; axis < low_m.size(); ++axis) {
        CAPTURE(axis);
        CHECK(low_m[axis] <= expected_low_m[axis]);
        CHECK(high_m[axis] >= expected_high_m[axis]);
        const f32 inward_low_m = std::nextafter(static_cast<f32>(low_m[axis]), infinity);
        const f32 inward_high_m = std::nextafter(static_cast<f32>(high_m[axis]), -infinity);
        CHECK(static_cast<f64>(inward_low_m) > expected_low_m[axis]);
        CHECK(static_cast<f64>(inward_high_m) < expected_high_m[axis]);
        nearest_low_would_clip |=
            static_cast<f64>(static_cast<f32>(expected_low_m[axis])) > expected_low_m[axis];
        nearest_high_would_clip |=
            static_cast<f64>(static_cast<f32>(expected_high_m[axis])) < expected_high_m[axis];
    }
    CHECK(nearest_low_would_clip);
    CHECK(nearest_high_would_clip);
}
