#pragma once

#include "cogitar/math/convex_hull.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "sample_random.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

namespace hx::test {

using Points = std::vector<math::Vec3>;

inline f32 signed_unit(MathRandom& random) {
    return random.next_f32_unit() * 2.0f - 1.0f;
}

inline math::Vec3 random_direction(MathRandom& random) {
    for (;;) {
        const math::Vec3 v{signed_unit(random), signed_unit(random), signed_unit(random)};
        const f32 length_squared_value = math::length_squared(v);
        if (length_squared_value > 0.01f && length_squared_value <= 1.0f) return math::normalize(v);
    }
}

inline Points sphere_surface(u32 count, f32 radius_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i)
        points.push_back(random_direction(random) * radius_m);
    return points;
}

inline Points cube_surface(u32 count, f32 half_extent_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const u32 face = random.next_u32() % 6u;
        const f32 side = face < 3u ? half_extent_m : -half_extent_m;
        const f32 u = signed_unit(random) * half_extent_m;
        const f32 v = signed_unit(random) * half_extent_m;
        const u32 axis = face % 3u;
        points.push_back(axis == 0u   ? math::Vec3{side, u, v}
                         : axis == 1u ? math::Vec3{u, side, v}
                                      : math::Vec3{u, v, side});
    }
    return points;
}

inline Points cylinder_surface(u32 count, f32 radius_m, f32 half_height_m, u32 seed) {
    MathRandom random(seed);
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const f32 angle = random.next_f32_unit() * 2.0f * std::numbers::pi_v<f32>;
        const math::Vec3 rim{math::cos(angle) * radius_m, 0.0f, math::sin(angle) * radius_m};
        if (random.next_u32() % 2u == 0u) {
            points.push_back(rim + math::Vec3{0.0f, signed_unit(random) * half_height_m, 0.0f});
        } else {
            const f32 cap = random.next_u32() % 2u == 0u ? half_height_m : -half_height_m;
            points.push_back(rim * std::sqrt(random.next_f32_unit()) + math::Vec3{0.0f, cap, 0.0f});
        }
    }
    return points;
}

inline Points clusters(u32 count, u32 seed) {
    MathRandom random(seed);
    std::array<math::Vec3, 5> centres_m{};
    for (math::Vec3& centre : centres_m) {
        centre = math::Vec3{signed_unit(random), signed_unit(random), signed_unit(random)} * 10.0f;
    }
    Points points;
    for (u32 i = 0; i < count; ++i) {
        const math::Vec3 centre = centres_m[random.next_u32() % centres_m.size()];
        // Preserve the original draw order rather than relying on operand evaluation order.
#if defined(_WIN32)
        const f32 radius = random.next_f32_unit();
        const auto direction = random_direction(random);
#else
        const auto direction = random_direction(random);
        const f32 radius = random.next_f32_unit();
#endif
        points.push_back(centre + direction * radius);
    }
    return points;
}

// A 2 m long, 2 mm thick needle 100 m from the origin: long thin faces whose planes are set by
// coordinates only a few f32 steps apart.
inline Points needle(u32 count, u32 seed) {
    Points points = sphere_surface(count, 1.0e-3f, seed);
    for (math::Vec3& p : points)
        p = {p.x * 1000.0f, p.y + 100.0f, p.z};
    return points;
}

// Keep the order stable: each input has a corresponding output fingerprint.
template <class Visit>
void visit_hull_inputs(Visit visit) {
    using namespace math;
    const Points tetrahedron{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    visit(tetrahedron, {});
    auto corners = [](f32 r) {
        Points p;
        for (u32 i = 0; i < 8; ++i)
            p.push_back({(i & 1u) ? r : -r, (i & 2u) ? r : -r, (i & 4u) ? r : -r});
        return p;
    };
    Points cube = corners(0.5f);
    MathRandom random(0x51c0u);
    for (u32 i = 0; i < 2000; ++i)
        cube.push_back(Vec3{signed_unit(random), signed_unit(random), signed_unit(random)} * 0.5f);
    for (Vec3 p : cube_surface(2000, 0.5f, 0x5eedu))
        cube.push_back(p);
    visit(cube, {});
    Points solid;
    const f32 golden = (1.0f + std::sqrt(5.0f)) * 0.5f;
    for (f32 a : {-1.0f, 1.0f})
        for (f32 b : {-golden, golden})
            solid.insert(solid.end(), {{0, a, b}, {a, b, 0}, {b, 0, a}});
    visit(solid, {});
    Points duplicates;
    for (u32 i = 0; i < 4; ++i)
        for (Vec3 p : corners(2))
            duplicates.push_back(p);
    visit(duplicates, {});
    Points apex = corners(1);
    apex.insert(apex.end(), 64, Vec3{});
    apex.push_back({0, 20, 0});
    visit(apex, {});
    Points far = corners(1);
    MathRandom offset(0xfa7u);
    for (u32 i = 0; i < 500; ++i)
        far.push_back({signed_unit(offset), signed_unit(offset), signed_unit(offset)});
    for (auto& p : far)
        p += Vec3{1e4f, -2e4f, 3e4f};
    visit(far, {});
    for (u32 n : {4u, 5u, 16u, 100u, 1000u, 10000u, 100000u}) {
        visit(sphere_surface(n, 1, 0x100u + n), {});
        visit(cube_surface(n, 0.75f, 0x200u + n), {});
        visit(cylinder_surface(n, 0.5f, 2, 0x300u + n), {});
        visit(clusters(n, 0x400u + n), {});
    }
    visit(sphere_surface(100000, 3, 0x500u), {});
    visit(cube_surface(100000, 0.75f, 0x600u), {});
    visit(cylinder_surface(100000, 0.5f, 2, 0x700u), {});
    visit(clusters(100000, 0x800u), {});
    visit(sphere_surface(5000, 1, 0x900u), {});
    for (f32 t : {1e-3f, 1e-2f}) {
        visit(sphere_surface(5000, 1, 0x900u), {.tolerance_m = t});
        visit(cylinder_surface(5000, 0.5f, 2, 0x901u), {.tolerance_m = t});
    }
    for (f32 t : {1e-3f, 5e-2f})
        for (u32 seed = 0; seed < 8; ++seed)
            for (u32 n : {26u, 92u, 314u, 1597u}) {
                for (const auto& p : {sphere_surface(n, 1, seed), cube_surface(n, 0.75f, seed),
                                      cylinder_surface(n, 0.5f, 2, seed), clusters(n, seed)})
                    visit(p, {.tolerance_m = t});
            }
    for (f32 t : {0.0f, 1e-3f})
        for (u32 seed = 0; seed < 25; ++seed)
            for (u32 n : {17u, 26u, 92u, 314u, 709u, 1597u})
                visit(needle(n, seed), {.tolerance_m = t});
    for (u32 n : {11u, 13u, 17u, 23u})
        visit(needle(n, 56), {.tolerance_m = 1e-3f});
    visit(needle(17, 121), {.tolerance_m = 1e-3f});
    visit(needle(92, 1213), {.tolerance_m = 1e-4f});
    visit(needle(150, 74), {});
    constexpr f32 big = std::numeric_limits<f32>::max();
    Points large{
        {big, big, big}, {big * 0.9f, big, big}, {big, big * 0.9f, big}, {big, big, big * 0.9f}};
    visit(large, {});
    for (auto& p : large)
        p = p * 0.5f;
    visit(large, {});
    for (u32 limit : {4u, 5u, 32u, 200u, 5000u})
        visit(sphere_surface(5000, 1, 0xa00u), {.vertex_count_max = limit});
    visit({}, {});
    visit({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {});
    constexpr f32 inf = std::numeric_limits<f32>::infinity();
    for (f32 bad : {std::numeric_limits<f32>::quiet_NaN(), inf, -inf})
        for (u32 lane = 0; lane < 3; ++lane) {
            Points p = tetrahedron;
            (lane == 0 ? p[2].x : lane == 1 ? p[2].y : p[2].z) = bad;
            visit(p, {});
        }
    visit(Points(10, Vec3{}), {});
    visit(Points(10, Vec3{3, -4, 5}), {});
    Points line, plane;
    for (u32 i = 0; i < 20; ++i)
        line.push_back(Vec3{1, 2, 3} + Vec3{1, -1, 2} * static_cast<f32>(i));
    visit(line, {});
    for (u32 i = 0; i < 100; ++i) {
        const f32 u = static_cast<f32>(i % 10), v = static_cast<f32>(i / 10);
        plane.push_back({u, v, u + v});
    }
    visit(plane, {});
    plane.push_back(Vec3{4.5f, 4.5f, 9} + Vec3{1, 1, -1} * 1e-4f);
    visit(plane, {.tolerance_m = 1e-3f});
    visit(plane, {.tolerance_m = 1e-5f});
}

struct HullBuffers {
    explicit HullBuffers(const math::ConvexHullSizes& sizes)
        : vertices(sizes.vertex_count_max), indices(sizes.vertex_count_max),
          faces(sizes.face_count_max), edges(sizes.half_edge_count_max),
          scratch(sizes.scratch_bytes) {}

    math::ConvexHullSpans output() {
        return {vertices, indices, faces, edges};
    }

    Points vertices;
    std::vector<u32> indices;
    std::vector<math::ConvexHullFace> faces;
    std::vector<math::ConvexHullHalfEdge> edges;
    std::vector<std::byte> scratch;
};
}
