#include "cogitar/math/convex_clip.hpp"
#include "hx/test/test.hpp"

#include <array>
#include <bit>
#include <cmath>

using namespace hx;
using namespace hx::math;

namespace {

constexpr Aabbd cube{{0, 0, 0}, {1, 1, 1}};

// Hash the logical output stream, not allocator state or host byte order.
u64 digest(const std::vector<ConvexPolyhedrond>& cells) {
    u64 hash = 14695981039346656037ull;
    auto mix = [&](u64 word) { hash = (hash ^ word) * 1099511628211ull; };
    for (const auto& cell : cells) {
        mix(cell.faces.size());
        for (const auto& face : cell.faces) {
            mix(face.size());
            for (const auto v : face) {
                mix(std::bit_cast<u64>(v.x));
                mix(std::bit_cast<u64>(v.y));
                mix(std::bit_cast<u64>(v.z));
            }
        }
    }
    return hash;
}

f64 volume_m3(const ConvexPolyhedrond& hull) {
    f64 sum = 0;
    for (const auto& face : hull.faces) {
        for (usize i = 2; i < face.size(); ++i) {
            sum += dot(face[0], cross(face[i - 1], face[i]));
        }
    }
    return sum / 6;
}

void check_cell(const ConvexPolyhedrond& hull, Vec3d seed) {
    REQUIRE(hull.faces.size() >= 4);
    for (const auto& face : hull.faces) {
        REQUIRE(face.size() >= 3);
        Vec3d normal{};
        for (usize i = 0; i < face.size(); ++i) {
            const auto a = face[i];
            const auto b = face[(i + 1) % face.size()];
            normal = normal + cross(a, b);
            usize twins = 0;
            for (const auto& other : hull.faces) {
                for (usize j = 0; j < other.size(); ++j) {
                    if (other[j] == b && other[(j + 1) % other.size()] == a) {
                        ++twins;
                    }
                }
            }
            CHECK(twins == 1);
        }
        REQUIRE(length(normal) > 0);
        normal = normal / length(normal);
        CHECK(dot(normal, seed - face[0]) <= 1e-12);
        for (const auto& other : hull.faces) {
            for (auto v : other) {
                CHECK(dot(normal, v - face[0]) <= 1e-12);
            }
        }
    }
}

}

TEST_CASE("convex_clip_axis_keeps_the_back_half_space") {
    const auto box = box_hull(cube);
    const auto left = clip_convex(box, {{1, 0, 0}, -0.25});
    const auto right = clip_convex(box, {{-1, 0, 0}, 0.25});
    CHECK(volume_m3(left) == 0.25);
    CHECK(volume_m3(right) == 0.75);
    CHECK(left.faces.size() == 6);
    CHECK(right.faces.size() == 6);
    check_cell(left, {0, 0, 0});
    check_cell(right, {1, 1, 1});
}

TEST_CASE("convex_clip_diagonal_closes_through_existing_vertices_and_edges") {
    const auto box = box_hull(cube);
    const auto corner = clip_convex(box, {{1, 1, 1}, -1});
    CHECK(volume_m3(corner) == 1.0 / 6);
    CHECK(volume_m3(clip_convex(box, {{-1, -1, -1}, 1})) == 5.0 / 6);
    check_cell(corner, {0, 0, 0});
    const auto prism = clip_convex(box, {{1, 1, 0}, -1});
    CHECK(volume_m3(prism) == 0.5);
    check_cell(prism, {0, 0, 0});
}

TEST_CASE("convex_clip_missing_or_tangent_planes_never_leave_flat_cells") {
    const auto box = box_hull(cube);
    for (double d : {0., 1.}) {
        CHECK(clip_convex(box, {{1, 0, 0}, d}).faces.empty());
        CHECK(clip_convex(box, {{-1, 0, 0}, -d}).faces == box.faces);
    }
    CHECK(box_hull({{0, 0, 0}, {0, 1, 1}}).faces.empty());
}

TEST_CASE("convex_clip_regular_grid_has_equal_axis_aligned_boxes") {
    std::vector<Vec3d> points;
    for (double x : {0.25, 0.75})
        for (double y : {0.25, 0.75})
            for (double z : {0.25, 0.75})
                points.push_back({x, y, z});
    const auto cells = voronoi_cells(points, cube);
    REQUIRE(cells.size() == points.size());
    for (usize i = 0; i < cells.size(); ++i) {
        check_cell(cells[i], points[i]);
        CHECK(volume_m3(cells[i]) == 0.125);
        CHECK(cells[i].faces.size() == 6);
        for (const auto& face : cells[i].faces) {
            for (auto v : face) {
                const auto d = v - points[i];
                CHECK(std::abs(d.x) == 0.25);
                CHECK(std::abs(d.y) == 0.25);
                CHECK(std::abs(d.z) == 0.25);
            }
        }
    }
}

TEST_CASE("convex_clip_coplanar_duplicate_and_exterior_sites_preserve_input_slots") {
    const Vec3d a{0.25, 0.5, 0.5}, b{0.75, 0.5, 0.5};
    const auto cells = voronoi_cells(std::array{a, b, a, Vec3d{1.01, 0.5, 0.5}}, cube);
    REQUIRE(cells.size() == 4);
    CHECK(volume_m3(cells[0]) == 0.5);
    CHECK(volume_m3(cells[1]) == 0.5);
    CHECK(cells[2].faces.empty());
    CHECK(cells[3].faces.empty());
    CHECK(voronoi_cells({}, cube).empty());
}

TEST_CASE("convex_clip_coplanar_sites_on_the_boundary_partition_the_full_depth") {
    constexpr Vec3d points[]{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
    const auto cells = voronoi_cells(points, cube);
    REQUIRE(cells.size() == 4);
    for (usize i = 0; i < cells.size(); ++i) {
        check_cell(cells[i], points[i]);
        CHECK(volume_m3(cells[i]) == 0.25);
    }
}

TEST_CASE("convex_clip_oblique_cells_partition_non_box_bounds") {
    const auto bounds = clip_convex(box_hull(cube), {{1, 1, 1}, -1});
    constexpr Vec3d points[]{{0.1, 0.1, 0.1}, {0.52, 0.12, 0.23}, {0.05, 0.7, 0.18},
                             {0.12, 0.14, 0.68}, {0.3, 0.29, 0.27}};
    const auto cells = voronoi_cells(points, bounds);
    REQUIRE(cells.size() == std::size(points));
    f64 total = 0;
    for (usize i = 0; i < cells.size(); ++i) {
        check_cell(cells[i], points[i]);
        total += volume_m3(cells[i]);
    }
    CHECK(std::abs(total * 6 - 1) < 1e-12);
    CHECK(digest(cells) == 11121999851716923621ull);
}

TEST_CASE("convex_clip_cospherical_sites_keep_every_cell_at_a_shared_vertex") {
    constexpr Vec3d centre{0.5, 0.5, 0.5};
    for (int n : {32, 64, 512}) {
        std::vector<Vec3d> points;
        for (int i = 0; i < n; ++i) {
            const double z = (2.0 * i + 1) / n - 1;
            const double r = std::sqrt(1 - z * z);
            const double angle = i * 2.399963229728653;
            points.push_back(centre + 0.3 * Vec3d{r * std::cos(angle), r * std::sin(angle), z});
        }
        for (bool add_centre : {false, true}) {
            CAPTURE(n);
            CAPTURE(add_centre);
            if (add_centre) {
                points.push_back(centre);
            }
            const auto cells = voronoi_cells(points, cube);
            REQUIRE(cells.size() == points.size());
            usize empty = 0;
            double sum = 0;
            for (const auto& cell : cells) {
                empty += cell.faces.empty();
                sum += volume_m3(cell);
                for (const auto& face : cell.faces) {
                    for (usize j = 0; j < face.size(); ++j) {
                        CHECK(face[j] != face[(j + 1) % face.size()]);
                    }
                }
            }
            CHECK(empty == 0);
            CHECK(std::abs(sum - 1) <= 1e-12);
        }
    }
}
