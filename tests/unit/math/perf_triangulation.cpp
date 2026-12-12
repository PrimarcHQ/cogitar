#include "cogitar/math/triangulation.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <vector>

using namespace hx;
using namespace hx::math;

namespace {

constexpr usize round_count = 7;
using Clock = std::chrono::steady_clock;

f64 since_ms(Clock::time_point start) {
    return std::chrono::duration<f64, std::milli>(Clock::now() - start).count();
}

f64 median(std::array<f64, round_count> samples) {
    std::ranges::sort(samples);
    return samples[round_count / 2];
}

f64 unit(test::MathRandom& random) { return (static_cast<f64>(random.next_u32()) + 0.5) * 0x1p-32; }

// A star-shaped outline of outline_count vertices with ten polygonal holes of 30 vertices each.
struct Polygon {
    std::vector<Vec2d> vertices;
    std::vector<u32> ring_sizes;
};

Polygon make_polygon(u32 outline_count) {
    test::MathRandom random(0x7a11u);
    Polygon polygon;
    for (u32 i = 0; i < outline_count; ++i) {
        const f64 angle = 2 * std::numbers::pi * i / outline_count;
        const f64 r = 100.0 * (0.5 + 0.5 * unit(random));
        polygon.vertices.push_back({r * std::cos(angle), r * std::sin(angle)});
    }
    polygon.ring_sizes.push_back(outline_count);
    for (u32 hole = 0; hole < 10; ++hole) {
        const f64 cx = -36.0 + 16.0 * (hole % 5), cy = hole < 5 ? -12.0 : 12.0;
        for (u32 i = 0; i < 30; ++i) {
            const f64 angle = -2 * std::numbers::pi * i / 30;
            polygon.vertices.push_back({cx + 5 * std::cos(angle), cy + 5 * std::sin(angle)});
        }
        polygon.ring_sizes.push_back(30);
    }
    return polygon;
}

}

std::vector<Vec2d> random_points(u32 count) {
    test::MathRandom random(0xd31au);
    std::vector<Vec2d> points;
    for (u32 i = 0; i < count; ++i) points.push_back({unit(random) * 1000, unit(random) * 1000});
    return points;
}

int main() {
    for (const u32 count : {1000u, 10000u, 100000u}) {
        const std::vector<Vec2d> points = random_points(count);
        std::vector<Vec2> narrow;
        for (const Vec2d p : points) narrow.push_back({static_cast<f32>(p.x), static_cast<f32>(p.y)});
        // The other diagonal of disjoint triangle pairs: every one forces a flip and none can cross.
        std::vector<Edge2> constraints;
        {
            const Triangulation plain = delaunay_triangulate(points);
            std::vector<u8> taken(plain.triangles.size() / 3, 0);
            for (u32 h = 0; h < plain.triangles.size() && constraints.size() < count / 20; ++h) {
                const u32 twin = plain.halfedges[h];
                if (twin == no_halfedge || taken[h / 3] || taken[twin / 3]) continue;
                const u32 a = plain.triangles[h], b = plain.triangles[h - h % 3 + (h + 1) % 3];
                const u32 c = plain.triangles[h - h % 3 + (h + 2) % 3];
                const u32 d = plain.triangles[twin - twin % 3 + (twin + 2) % 3];
                if (orient2d(points[c], points[d], points[a]) * orient2d(points[c], points[d], points[b]) >= 0) {
                    continue;
                }
                taken[h / 3] = taken[twin / 3] = 1;
                constraints.push_back({c, d});
            }
        }
        std::array<f64, round_count> ms64{}, ms32{}, ms_constrained{};
        for (usize round = 0; round < round_count; ++round) {
            auto start = Clock::now();
            const Triangulation t64 = delaunay_triangulate(points);
            ms64[round] = since_ms(start);
            start = Clock::now();
            const Triangulation t32 = delaunay_triangulate(std::span<const Vec2>(narrow));
            ms32[round] = since_ms(start);
            start = Clock::now();
            const Triangulation tc = delaunay_triangulate(points, constraints);
            ms_constrained[round] = since_ms(start);
            if (t64.status != TriangulationStatus::ok || t32.status != TriangulationStatus::ok ||
                tc.status != TriangulationStatus::ok) {
                std::printf("failed at %u points: %d %d %d\n", count, static_cast<int>(t64.status), static_cast<int>(t32.status), static_cast<int>(tc.status));
                return 1;
            }
        }
        std::printf("delaunay %u points: f64 %.3f ms, f32 %.3f ms, f64 with %zu constraints %.3f ms (median of %zu)\n",
                    count, median(ms64), median(ms32), constraints.size(), median(ms_constrained),
                    round_count);
    }
    for (const u32 outline : {700u, 7000u}) {
        const Polygon polygon = make_polygon(outline);
        std::array<f64, round_count> ms{};
        usize triangle_count = 0;
        for (usize round = 0; round < round_count; ++round) {
            const auto start = Clock::now();
            const PolygonTriangulation result = triangulate_polygon(polygon.vertices, polygon.ring_sizes);
            ms[round] = since_ms(start);
            triangle_count = result.triangles.size() / 3;
        }
        std::printf("ear clip %zu vertices, 10 holes: %.3f ms (median of %zu), %zu triangles\n",
                    polygon.vertices.size(), median(ms), round_count, triangle_count);
    }
}
