#include "cogitar/math/convex_hull.hpp"
#include "convex_hull_clouds.hpp"
#include "hx/test/test.hpp"

#include <bit>
#include <iterator>

using namespace hx;
using namespace hx::math;
using namespace hx::test;

namespace {
// Hash explicit little-endian fields, never padding.
u64 fingerprint(const Points& points, const ConvexHullOptions& options) {
    u64 hash = 14695981039346656037ull;
    auto byte = [&](u8 b) { hash = (hash ^ b) * 1099511628211ull; };
    auto word = [&](u32 w) {
        for (u32 shift = 0; shift < 32; shift += 8)
            byte(static_cast<u8>(w >> shift));
    };
    auto scalar = [&](f32 f) { word(std::bit_cast<u32>(f)); };
    auto vector = [&](Vec3 v) {
        scalar(v.x);
        scalar(v.y);
        scalar(v.z);
    };
    const auto hull = build_convex_hull(points, options);
    if (!hull) {
        byte(static_cast<u8>(hull.error()));
        return hash;
    }
    word(static_cast<u32>(hull->vertices_m.size()));
    word(static_cast<u32>(hull->point_indices.size()));
    word(static_cast<u32>(hull->faces.size()));
    word(static_cast<u32>(hull->half_edges.size()));
    for (Vec3 v : hull->vertices_m)
        vector(v);
    for (u32 i : hull->point_indices)
        word(i);
    for (const auto& f : hull->faces) {
        word(f.first_half_edge_index);
        word(f.half_edge_count);
        vector(f.plane.normal);
        scalar(f.plane.distance_m);
    }
    for (const auto& e : hull->half_edges) {
        word(e.vertex_index);
        word(e.twin_index);
        word(e.next_index);
        word(e.face_index);
    }
    scalar(hull->tolerance_m);
    byte(hull->is_vertex_count_limited);
    return hash;
}
}

TEST_CASE("convex_hull_output_matches_its_1_2_digests") {
    // Cluster inputs preserve the original random draw order on each platform.
    static constexpr u64 expected[]{
#include "convex_hull_digests.inc"
    };
    usize index = 0;
    visit_hull_inputs([&](const Points& points, const ConvexHullOptions& options) {
        CAPTURE(index);
        REQUIRE(index < std::size(expected));
        CHECK(fingerprint(points, options) == expected[index]);
        ++index;
    });
    CHECK(index == std::size(expected));
}
