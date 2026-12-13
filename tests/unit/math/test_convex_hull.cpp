#include "cogitar/math/convex_hull.hpp"
#include "cogitar/math/vecd.hpp"
#include "convex_hull_builder.hpp"
#include "convex_hull_clouds.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <numbers>
#include <span>
#include <utility>
#include <vector>

using namespace hx;
using namespace hx::math;
using namespace hx::test;

namespace {

f64 plane_distance_m(const Plane& plane, Vec3 p) {
    return dot(to_f64(plane.normal), to_f64(p)) + static_cast<f64>(plane.distance_m);
}

enum class Containment : u8 { every_point, hull_vertices };

// Checks topology and orientation on every face. Points are tested against a stride of faces
// that keeps each check near 2e7 plane tests, so 100k-vertex hulls stay affordable in Debug.
void check_hull(const Points& points, const ConvexHull& hull,
                Containment containment = Containment::every_point) {
    const u32 vertex_count = static_cast<u32>(hull.vertices_m.size());
    const u32 face_count = static_cast<u32>(hull.faces.size());
    const u32 half_edge_count = static_cast<u32>(hull.half_edges.size());
    REQUIRE(vertex_count >= 4);
    REQUIRE(face_count >= 4);
    REQUIRE(half_edge_count % 2 == 0);
    CHECK(static_cast<i64>(vertex_count) - half_edge_count / 2 + face_count == 2);
    REQUIRE(hull.point_indices.size() == vertex_count);
    for (u32 v = 0; v < vertex_count; ++v) {
        REQUIRE(hull.point_indices[v] < points.size());
        CHECK(hull.vertices_m[v] == points[hull.point_indices[v]]);
    }
    std::vector<u32> vertex_use(vertex_count, 0);
    Vec3d inside_m{0.0, 0.0, 0.0};
    for (const Vec3 v : hull.vertices_m)
        inside_m = inside_m + to_f64(v);
    inside_m = inside_m / static_cast<f64>(vertex_count);
    u32 expected_first = 0;
    for (u32 f = 0; f < face_count; ++f) {
        const ConvexHullFace& face = hull.faces[f];
        REQUIRE(face.first_half_edge_index == expected_first);
        REQUIRE(face.half_edge_count >= 3);
        expected_first += face.half_edge_count;
        REQUIRE(expected_first <= half_edge_count);
        CHECK(std::abs(length_squared(face.plane.normal) - 1.0f) < 1.0e-6f);
        // Outward: the vertex average is strictly inside a solid hull.
        CHECK(plane_distance_m(face.plane, to_f32(inside_m)) < 0.0);
        Vec3d loop_normal{0.0, 0.0, 0.0};
        for (u32 k = 0; k < face.half_edge_count; ++k) {
            const u32 e = face.first_half_edge_index + k;
            const ConvexHullHalfEdge& edge = hull.half_edges[e];
            REQUIRE(edge.vertex_index < vertex_count);
            REQUIRE(edge.next_index < half_edge_count);
            REQUIRE(edge.twin_index < half_edge_count);
            CHECK(edge.face_index == f);
            CHECK(edge.next_index ==
                  face.first_half_edge_index + (k + 1 == face.half_edge_count ? 0 : k + 1));
            const ConvexHullHalfEdge& twin = hull.half_edges[edge.twin_index];
            CHECK(twin.twin_index == e);
            CHECK(twin.face_index != f);
            CHECK(twin.vertex_index == hull.half_edges[edge.next_index].vertex_index);
            ++vertex_use[edge.vertex_index];
            const Vec3d a = to_f64(hull.vertices_m[edge.vertex_index]);
            const Vec3d b = to_f64(hull.vertices_m[hull.half_edges[edge.next_index].vertex_index]);
            loop_normal = loop_normal + cross(a, b);
        }
        // Newell's normal: counter-clockwise from outside agrees with the plane normal.
        CHECK(dot(loop_normal, to_f64(face.plane.normal)) > 0.0);
        CHECK(std::isfinite(face.plane.distance_m));
        // The winding test above passes a polygon with a reflex corner, so each corner is
        // tested too: a vertex must not lie inside the chord joining its two neighbours.
        f64 reflex_depth_m = 0.0;
        const auto corner = [&](u32 k) {
            const u32 e = face.first_half_edge_index + k % face.half_edge_count;
            return to_f64(hull.vertices_m[hull.half_edges[e].vertex_index]);
        };
        for (u32 k = 0; k < face.half_edge_count; ++k) {
            const Vec3d previous = corner(k + face.half_edge_count - 1);
            const Vec3d current = corner(k);
            const Vec3d next = corner(k + 1);
            const Vec3d inward = cross(to_f64(face.plane.normal), next - previous);
            const f64 inward_length = length(inward);
            if (inward_length > 0.0) {
                reflex_depth_m =
                    std::max(reflex_depth_m, dot(inward, current - previous) / inward_length);
            }
        }
        CHECK(reflex_depth_m <= static_cast<f64>(hull.tolerance_m));
    }
    CHECK(std::isfinite(hull.tolerance_m));
    CHECK(expected_first == half_edge_count);
    for (const u32 use : vertex_use)
        CHECK(use >= 3);
    const f64 tolerance_m = static_cast<f64>(hull.tolerance_m);
    f64 point_excess_m = -std::numeric_limits<f64>::max();
    f64 vertex_excess_m = -std::numeric_limits<f64>::max();
    const u64 test_count = u64{face_count} * (points.size() + vertex_count);
    const u32 face_stride = static_cast<u32>(std::max<u64>(1, test_count / 20'000'000));
    for (u32 f = 0; f < face_count; f += face_stride) {
        const Plane& plane = hull.faces[f].plane;
        if (containment == Containment::every_point) {
            for (const Vec3 p : points) {
                point_excess_m = std::max(point_excess_m, plane_distance_m(plane, p));
            }
        }
        for (const Vec3 v : hull.vertices_m) {
            vertex_excess_m = std::max(vertex_excess_m, plane_distance_m(plane, v));
        }
    }
    CHECK(point_excess_m <= tolerance_m);
    CHECK(vertex_excess_m <= tolerance_m);
}

ConvexHull build_ok(const Points& points, const ConvexHullOptions& options = {}) {
    auto hull = build_convex_hull(points, options);
    REQUIRE(hull.has_value());
    return std::move(*hull);
}

ConvexHullError build_error(const Points& points, const ConvexHullOptions& options = {}) {
    const auto hull = build_convex_hull(points, options);
    REQUIRE_FALSE(hull.has_value());
    return hull.error();
}

bool has_face(const ConvexHull& hull, Vec3 normal, f32 distance_m, u32 vertex_count) {
    return std::ranges::any_of(hull.faces, [&](const ConvexHullFace& face) {
        return nearly_equal(face.plane.normal, normal, 1.0e-6f) &&
               std::abs(face.plane.distance_m - distance_m) < 1.0e-5f &&
               face.half_edge_count == vertex_count;
    });
}

Points cube_corners(f32 half_extent_m) {
    Points points;
    for (u32 i = 0; i < 8; ++i) {
        points.push_back({(i & 1u) ? half_extent_m : -half_extent_m,
                          (i & 2u) ? half_extent_m : -half_extent_m,
                          (i & 4u) ? half_extent_m : -half_extent_m});
    }
    return points;
}

void check_unit_cube_faces(const ConvexHull& hull, f32 half_extent_m) {
    CHECK(hull.vertices_m.size() == 8);
    CHECK(hull.faces.size() == 6);
    CHECK(hull.half_edges.size() == 24);
    for (const Vec3 axis : {Vec3{1, 0, 0}, Vec3{0, 1, 0}, Vec3{0, 0, 1}}) {
        CHECK(has_face(hull, axis, -half_extent_m, 4));
        CHECK(has_face(hull, -axis, -half_extent_m, 4));
    }
}

}

TEST_CASE("convex_hull_of_tetrahedron_is_four_outward_triangles") {
    const Points points{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const ConvexHull hull = build_ok(points);
    CHECK(hull.vertices_m.size() == 4);
    CHECK(hull.faces.size() == 4);
    CHECK(hull.half_edges.size() == 12);
    CHECK_FALSE(hull.is_vertex_count_limited);
    CHECK(has_face(hull, {-1, 0, 0}, 0, 3));
    CHECK(has_face(hull, {0, -1, 0}, 0, 3));
    CHECK(has_face(hull, {0, 0, -1}, 0, 3));
    const f32 diagonal = 1.0f / std::sqrt(3.0f);
    CHECK(has_face(hull, {diagonal, diagonal, diagonal}, -diagonal, 3));
    check_hull(points, hull);
}

TEST_CASE("convex_hull_of_cube_with_interior_and_face_points_merges_six_quads") {
    Points points = cube_corners(0.5f);
    test::MathRandom random(0x51c0u);
    for (u32 i = 0; i < 2000; ++i) {
        points.push_back(Vec3{signed_unit(random), signed_unit(random), signed_unit(random)} *
                         0.5f);
    }
    // Points on faces and edges are coplanar with the corners and must not add vertices.
    for (const Vec3 p : cube_surface(2000, 0.5f, 0x5eedu))
        points.push_back(p);
    const ConvexHull hull = build_ok(points);
    check_unit_cube_faces(hull, 0.5f);
    for (const u32 index : hull.point_indices)
        CHECK(index < 8);
    check_hull(points, hull);
}

TEST_CASE("convex_hull_of_icosahedron_has_twenty_triangles") {
    const f32 golden = (1.0f + std::sqrt(5.0f)) * 0.5f;
    Points points;
    for (const f32 a : {-1.0f, 1.0f}) {
        for (const f32 b : {-golden, golden}) {
            points.push_back({0, a, b});
            points.push_back({a, b, 0});
            points.push_back({b, 0, a});
        }
    }
    const ConvexHull hull = build_ok(points);
    CHECK(hull.vertices_m.size() == 12);
    CHECK(hull.faces.size() == 20);
    CHECK(hull.half_edges.size() == 60);
    // Every face is equidistant from the centre: the inradius is golden^2 / sqrt(3).
    const f32 inradius_m = golden * golden / std::sqrt(3.0f);
    for (const ConvexHullFace& face : hull.faces) {
        CHECK(face.half_edge_count == 3);
        CHECK(std::abs(face.plane.distance_m + inradius_m) < 1.0e-5f);
    }
    check_hull(points, hull);
}

TEST_CASE("convex_hull_ignores_duplicate_points") {
    Points points;
    for (u32 copy = 0; copy < 4; ++copy) {
        for (const Vec3 p : cube_corners(2.0f))
            points.push_back(p);
    }
    const ConvexHull hull = build_ok(points);
    check_unit_cube_faces(hull, 2.0f);
    check_hull(points, hull);
}

TEST_CASE("convex_hull_encloses_a_cluster_with_an_isolated_apex") {
    // Identical interior points cannot be separated by a midpoint split.
    Points points = cube_corners(1.0f);
    points.insert(points.end(), 64, Vec3{0, 0, 0});
    points.push_back({0, 20, 0});
    check_hull(points, build_ok(points));
}

TEST_CASE("convex_hull_far_from_origin_scales_its_tolerance") {
    Points points = cube_corners(1.0f);
    test::MathRandom random(0xfa7u);
    for (u32 i = 0; i < 500; ++i) {
        points.push_back(Vec3{signed_unit(random), signed_unit(random), signed_unit(random)});
    }
    const Vec3 offset_m{1.0e4f, -2.0e4f, 3.0e4f};
    for (Vec3& p : points)
        p += offset_m;
    const ConvexHull hull = build_ok(points);
    // f32 spacing at 3e4 m is about 2 mm, so the floor follows the coordinates.
    CHECK(hull.tolerance_m > 1.0e-2f);
    CHECK(hull.tolerance_m < 1.0e-1f);
    CHECK(hull.vertices_m.size() == 8);
    CHECK(hull.faces.size() == 6);
    check_hull(points, hull);
}

TEST_CASE("convex_hull_of_random_clouds_contains_every_point") {
    struct Cloud {
        const char* name;
        Points points;
    };

    std::vector<Cloud> clouds;
    for (const u32 count : {4u, 5u, 16u, 100u, 1000u, 10000u}) {
        clouds.push_back({"sphere", sphere_surface(count, 1.0f, 0x100u + count)});
        clouds.push_back({"cube", cube_surface(count, 0.75f, 0x200u + count)});
        clouds.push_back({"cylinder", cylinder_surface(count, 0.5f, 2.0f, 0x300u + count)});
        clouds.push_back({"clusters", clusters(count, 0x400u + count)});
    }
    clouds.push_back({"sphere", sphere_surface(100000, 3.0f, 0x500u)});
    clouds.push_back({"cube", cube_surface(100000, 0.75f, 0x600u)});
    clouds.push_back({"cylinder", cylinder_surface(100000, 0.5f, 2.0f, 0x700u)});
    clouds.push_back({"clusters", clusters(100000, 0x800u)});
    for (const Cloud& cloud : clouds) {
        INFO(cloud.name << " " << cloud.points.size());
        const auto hull = build_convex_hull(cloud.points);
        if (cloud.points.size() == 4 && !hull.has_value()) {
            // Four random points on a cube surface can be coplanar.
            CHECK(hull.error() == ConvexHullError::coplanar_points);
            continue;
        }
        REQUIRE(hull.has_value());
        CHECK_FALSE(hull->is_vertex_count_limited);
        check_hull(cloud.points, *hull);
    }
}

TEST_CASE("convex_hull_of_random_clouds_with_coarse_tolerance_stays_within_it") {
    for (const f32 tolerance_m : {1.0e-3f, 1.0e-2f}) {
        CAPTURE(tolerance_m);
        const Points points = sphere_surface(5000, 1.0f, 0x900u);
        const ConvexHull fine = build_ok(points);
        const ConvexHull coarse = build_ok(points, {.tolerance_m = tolerance_m});
        CHECK(coarse.tolerance_m == tolerance_m);
        CHECK(coarse.vertices_m.size() < fine.vertices_m.size());
        check_hull(points, coarse);
        const Points cylinder = cylinder_surface(5000, 0.5f, 2.0f, 0x901u);
        check_hull(cylinder, build_ok(cylinder, {.tolerance_m = tolerance_m}));
    }
}

TEST_CASE("convex_hull_sweep_of_coarse_tolerances_stays_within_them") {
    u32 hull_count = 0;
    for (const f32 tolerance_m : {1.0e-3f, 5.0e-2f}) {
        for (u32 seed = 0; seed < 8; ++seed) {
            for (const u32 count : {26u, 92u, 314u, 1597u}) {
                for (const Points& points :
                     {sphere_surface(count, 1.0f, seed), cube_surface(count, 0.75f, seed),
                      cylinder_surface(count, 0.5f, 2.0f, seed), clusters(count, seed)}) {
                    INFO(tolerance_m << " " << seed << " " << count);
                    const auto hull = build_convex_hull(points, {.tolerance_m = tolerance_m});
                    if (!hull.has_value()) {
                        // A few dozen points can lie within a coarse tolerance of one plane.
                        CHECK(hull.error() == ConvexHullError::coplanar_points);
                        continue;
                    }
                    ++hull_count;
                    check_hull(points, *hull);
                }
            }
        }
    }
    CHECK(hull_count > 200);
}

TEST_CASE("convex_hull_of_thin_needle_far_from_origin_contains_every_point") {
    u32 hull_count = 0;
    for (const f32 tolerance_m : {0.0f, 1.0e-3f}) {
        for (u32 seed = 0; seed < 25; ++seed) {
            for (const u32 count : {17u, 26u, 92u, 314u, 709u, 1597u}) {
                INFO(tolerance_m << " " << seed << " " << count);
                const Points points = needle(count, seed);
                const auto hull = build_convex_hull(points, {.tolerance_m = tolerance_m});
                if (!hull.has_value()) {
                    // The needle is thinner than a millimetre tolerance allows for.
                    CHECK((hull.error() == ConvexHullError::coplanar_points ||
                           hull.error() == ConvexHullError::collinear_points));
                    continue;
                }
                ++hull_count;
                check_hull(points, *hull);
            }
        }
    }
    CHECK(hull_count > 150);
}

TEST_CASE("convex_hull_keeps_a_closed_hull_when_coarse_merges_collapse_a_needle") {
    constexpr std::pair<u32, u32> cases[]{{11, 56}, {13, 56}, {17, 56}, {23, 56}, {17, 121}};
    for (const auto& [count, seed] : cases) {
        CAPTURE(count);
        CAPTURE(seed);
        const Points points = needle(count, seed);
        const auto hull = build_convex_hull(points, {.tolerance_m = 1.0e-3f});
        CHECK(hull.has_value());
        if (!hull) continue;
        CHECK(hull->tolerance_m == 1.0e-3f);
        CHECK_FALSE(hull->is_vertex_count_limited);
        check_hull(points, *hull);
    }
}

TEST_CASE("convex_hull_merges_keep_every_point_enclosed") {
    // Before merges re-fitted their planes, point 90 was 1.46e-4 m outside a merged face.
    const Points points = needle(92, 1213);
    check_hull(points, build_ok(points, {.tolerance_m = 1.0e-4f}));
}

TEST_CASE("convex_hull_merges_keep_every_face_convex") {
    // Before merges were checked for reflex corners, a quad here had one 10.7 mm deep.
    const Points points = needle(150, 74);
    check_hull(points, build_ok(points));
}

TEST_CASE("convex_hull_reports_planes_beyond_f32_range") {
    const f32 big = std::numeric_limits<f32>::max();
    const Points points{
        {big, big, big}, {big * 0.9f, big, big}, {big, big * 0.9f, big}, {big, big, big * 0.9f}};
    // The outward plane of the near corner lies sqrt(3) * FLT_MAX from the origin.
    CHECK(build_error(points) == ConvexHullError::out_of_range);
    // Halving every coordinate brings every plane offset back inside f32 range.
    Points halved = points;
    for (Vec3& p : halved)
        p = p * 0.5f;
    const ConvexHull hull = build_ok(halved);
    for (const ConvexHullFace& face : hull.faces)
        CHECK(std::isfinite(face.plane.distance_m));
}

TEST_CASE("convex_hull_vertex_limit_keeps_a_valid_hull_of_input_points") {
    const Points points = sphere_surface(5000, 1.0f, 0xa00u);
    for (const u32 limit : {4u, 5u, 32u, 200u}) {
        CAPTURE(limit);
        const ConvexHull hull = build_ok(points, {.vertex_count_max = limit});
        CHECK(hull.is_vertex_count_limited);
        CHECK(hull.vertices_m.size() <= limit);
        // The hull is still closed and convex; only the input points may lie outside it.
        check_hull(points, hull, Containment::hull_vertices);
    }
    const ConvexHull unlimited = build_ok(points, {.vertex_count_max = 5000});
    CHECK_FALSE(unlimited.is_vertex_count_limited);
}

TEST_CASE("convex_hull_reports_degenerate_input") {
    CHECK(build_error({}) == ConvexHullError::too_few_points);
    CHECK(build_error({{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}) == ConvexHullError::too_few_points);
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const f32 infinity = std::numeric_limits<f32>::infinity();
    const Points tetrahedron{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (const f32 bad : {nan, infinity, -infinity}) {
        for (u32 lane = 0; lane < 3; ++lane) {
            Points points = tetrahedron;
            (lane == 0 ? points[2].x : lane == 1 ? points[2].y : points[2].z) = bad;
            CHECK(build_error(points) == ConvexHullError::non_finite_point);
        }
    }
    CHECK(build_error(Points(10, Vec3{0, 0, 0})) == ConvexHullError::coincident_points);
    CHECK(build_error(Points(10, Vec3{3, -4, 5})) == ConvexHullError::coincident_points);
    Points line;
    for (u32 i = 0; i < 20; ++i)
        line.push_back(Vec3{1, 2, 3} + Vec3{1, -1, 2} * static_cast<f32>(i));
    CHECK(build_error(line) == ConvexHullError::collinear_points);
    Points plane;
    for (u32 i = 0; i < 100; ++i) {
        const f32 u = static_cast<f32>(i % 10u);
        const f32 v = static_cast<f32>(i / 10u);
        plane.push_back(Vec3{u, v, u + v});
    }
    CHECK(build_error(plane) == ConvexHullError::coplanar_points);
    // Within the requested tolerance of a plane is still coplanar; beyond it builds a slab.
    Points slab = plane;
    slab.push_back(Vec3{4.5f, 4.5f, 9.0f} + Vec3{1, 1, -1} * 1.0e-4f);
    CHECK(build_error(slab, {.tolerance_m = 1.0e-3f}) == ConvexHullError::coplanar_points);
    check_hull(slab, build_ok(slab, {.tolerance_m = 1.0e-5f}));
}

namespace {
bool same(f32 a, f32 b) {
    return std::bit_cast<u32>(a) == std::bit_cast<u32>(b);
}

bool same(Vec3 a, Vec3 b) {
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

void compare(const ConvexHull& hull, const ConvexHullSpans& output,
             const ConvexHullCounts& counts) {
    REQUIRE(counts.vertex_count == hull.vertices_m.size());
    REQUIRE(counts.face_count == hull.faces.size());
    REQUIRE(counts.half_edge_count == hull.half_edges.size());
    CHECK(same(counts.tolerance_m, hull.tolerance_m));
    CHECK(counts.is_vertex_count_limited == hull.is_vertex_count_limited);
    for (usize i = 0; i < counts.vertex_count; ++i) {
        REQUIRE(same(hull.vertices_m[i], output.vertices_m[i]));
        if (!output.point_indices.empty())
            REQUIRE(hull.point_indices[i] == output.point_indices[i]);
    }
    for (usize i = 0; i < counts.face_count; ++i) {
        const auto& a = hull.faces[i];
        const auto& b = output.faces[i];
        REQUIRE(a.first_half_edge_index == b.first_half_edge_index);
        REQUIRE(a.half_edge_count == b.half_edge_count);
        REQUIRE(same(a.plane.normal, b.plane.normal));
        REQUIRE(same(a.plane.distance_m, b.plane.distance_m));
    }
    for (usize i = 0; i < counts.half_edge_count; ++i) {
        const auto& a = hull.half_edges[i];
        const auto& b = output.half_edges[i];
        REQUIRE(a.vertex_index == b.vertex_index);
        REQUIRE(a.twin_index == b.twin_index);
        REQUIRE(a.next_index == b.next_index);
        REQUIRE(a.face_index == b.face_index);
    }
}
}

TEST_CASE("convex_hull_into_matches_the_vector_path") {
    hull_detail::PoolReport peak{};
    visit_hull_inputs([&](const Points& points, const ConvexHullOptions& options) {
        CAPTURE(points.size());
        const auto owned = build_convex_hull(points, options);
        HullBuffers buffers(convex_hull_sizes(points.size(), options));
        const auto result =
            build_convex_hull_into(points, buffers.output(), buffers.scratch, options);
        REQUIRE(owned.has_value() == result.has_value());
        if (owned)
            compare(*owned, buffers.output(), *result);
        else
            CHECK(static_cast<u8>(result.error()) == static_cast<u8>(owned.error()));
        hull_detail::PoolReport report{};
        const auto measured =
            hull_detail::build_into(points, buffers.output(), buffers.scratch, options, &report);
        CHECK(measured.has_value() == owned.has_value());
        for (usize i = 0; i < peak.size(); ++i) {
            const auto& pool = report[i];
            if (pool.name &&
                (!peak[i].name || pool.peak * peak[i].capacity > peak[i].peak * pool.capacity))
                peak[i] = pool;
        }
    });
    for (const auto& pool : peak)
        if (pool.name) std::printf("%s %zu/%zu\n", pool.name, pool.peak, pool.capacity);
}

TEST_CASE("convex_hull_into_checks_final_counts_not_input_size") {
    std::array<Vec3, 64> vertices{};
    std::array<ConvexHullFace, 124> faces{};
    std::array<ConvexHullHalfEdge, 372> edges{};
    const ConvexHullSpans output{vertices, {}, faces, edges};
    Points points = sphere_surface(64, 1, 123);
    points.resize(1000, Vec3{});
    std::vector<std::byte> scratch(convex_hull_sizes(points.size()).scratch_bytes);
    const auto result = build_convex_hull_into(points, output, scratch);
    REQUIRE(result.has_value());
    compare(build_ok(points), output, *result);
    const auto too_many = build_convex_hull_into(sphere_surface(1000, 1, 123), output, scratch);
    REQUIRE_FALSE(too_many.has_value());
    CHECK(too_many.error() == ConvexHullIntoError::output_too_small);
    std::array<u32, 63> map{};
    for (auto short_span : {ConvexHullSpans{output.vertices_m.first(63), {}, faces, edges},
                            ConvexHullSpans{vertices, map, faces, edges},
                            ConvexHullSpans{vertices, {}, output.faces.first(123), edges},
                            ConvexHullSpans{vertices, {}, faces, output.half_edges.first(371)}}) {
        const auto short_result = build_convex_hull_into(points, short_span, scratch);
        REQUIRE_FALSE(short_result.has_value());
        CHECK(short_result.error() == ConvexHullIntoError::output_too_small);
    }
}

TEST_CASE("convex_hull_into_reports_scratch_exhausted") {
    const auto points = sphere_surface(1000, 1, 321);
    const auto sizes = convex_hull_sizes(points.size());
    HullBuffers buffers(sizes);
    const usize bytes = sizes.scratch_bytes_base + 4 * sizes.scratch_bytes_per_vertex;
    std::ranges::fill(buffers.scratch, std::byte{0xab});
    auto space = std::span(buffers.scratch);
    for (usize n : {usize{0}, bytes - 1, bytes}) {
        const auto result = build_convex_hull_into(points, buffers.output(), space.first(n));
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error() == ConvexHullIntoError::scratch_exhausted);
        CHECK(std::ranges::all_of(space.subspan(n),
                                  [](std::byte b) { return b == std::byte{0xab}; }));
    }
    REQUIRE(build_convex_hull_into(points, buffers.output(), space).has_value());
}

TEST_CASE("convex_hull_into_has_a_reproducible_retry_boundary") {
    const Points points{{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {0, 1, 0}, {-1, -1, 0}};
    constexpr usize boundary = 6320;
    const auto sizes = convex_hull_sizes(points.size());
    REQUIRE(sizes.scratch_bytes == boundary);
    HullBuffers buffers(sizes);
    alignas(8) std::array<std::byte, boundary + 8> raw{};
    for (usize offset : {0u, 8u}) {
        const auto space = std::span(raw).subspan(offset, boundary);
        const auto short_work =
            build_convex_hull_into(points, buffers.output(), space.first(boundary - 1));
        REQUIRE_FALSE(short_work.has_value());
        CHECK(short_work.error() == ConvexHullIntoError::scratch_exhausted);
        const auto retry = build_convex_hull_into(points, buffers.output(), space);
        REQUIRE(retry.has_value());
        CHECK(retry->vertex_count == 5);
    }
}

TEST_CASE("convex_hull_sizes_bound_hulls_and_grow_monotonically") {
    for (usize n = 0; n < 4; ++n) {
        const auto [v, f, e, b, p, s, a] = convex_hull_sizes(n);
        CHECK((v | f | e | b | p | s | a) == 0);
    }
    for (u32 n = 4; n <= 256; ++n) {
        const auto sizes = convex_hull_sizes(n);
        CHECK(sizes.scratch_bytes >= convex_hull_sizes(n - 1).scratch_bytes);
        CHECK(convex_hull_sizes(256, {n}).scratch_bytes <=
              convex_hull_sizes(256, {n + 1}).scratch_bytes);
    }
    constexpr auto max = std::numeric_limits<usize>::max();
    CHECK(convex_hull_sizes(max).scratch_bytes == max);
    const auto sizes = convex_hull_sizes(64);
    CHECK(sizes.vertex_count_max == 64);
    CHECK(sizes.face_count_max == 124);
    CHECK(sizes.half_edge_count_max == 372);
    CHECK(sizes.scratch_alignment <= alignof(std::max_align_t));
    const auto hull = build_ok(sphere_surface(64, 1, 123));
    CHECK(hull.faces.size() == sizes.face_count_max);
    CHECK(hull.half_edges.size() == sizes.half_edge_count_max);
}

TEST_CASE("convex_hull_into_ignores_scratch_contents_and_extra_space") {
    const auto points = clusters(1000, 23);
    const auto owned = build_ok(points);
    const auto sizes = convex_hull_sizes(points.size());
    for (usize factor : {1u, 2u}) {
        HullBuffers buffers(sizes);
        buffers.scratch.assign(factor * sizes.scratch_bytes, std::byte{0xff});
        const auto result = build_convex_hull_into(points, buffers.output(), buffers.scratch);
        REQUIRE(result.has_value());
        compare(owned, buffers.output(), *result);
    }
}
#if defined(HX_POSIX)
TEST_CASE("convex_hull_into_checks_scratch_alignment") {
    CHECK(child_rejects([] {
        const auto points = sphere_surface(10, 1, 42);
        HullBuffers buffers(convex_hull_sizes(points.size()));
        (void)build_convex_hull_into(points, buffers.output(),
                                     std::span(buffers.scratch).subspan(1));
    }));
}
#endif
