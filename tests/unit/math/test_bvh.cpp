#include "cogitar/math/bvh.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/projection.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

using namespace hx;
using namespace hx::math;

namespace hx::math {
struct BvhLayoutTest {
    // Queries cannot distinguish every parent link or slot. Mix fields, not padding or host bytes.
    static u64 hash(const std::vector<Aabb>& boxes) {
        Bvh tree({.margin_m = 0});
        std::vector<u64> data;
        for (usize i = 0; i < boxes.size(); ++i) data.push_back((u64{1} << 40) + i);
        tree.build(boxes, data);
        REQUIRE(tree.validate());
        u64 value = 14695981039346656037ull;
        const auto mix = [&](u64 word) { value = (value ^ word) * 1099511628211ull; };
        for (const auto& node : tree.nodes_) {
            for (Vec3 v : {node.box_m.min_m, node.box_m.max_m}) {
                mix(std::bit_cast<u32>(v.x));
                mix(std::bit_cast<u32>(v.y));
                mix(std::bit_cast<u32>(v.z));
            }
            mix(node.parent);
            mix(node.child1);
            mix(node.child2);
            mix(static_cast<u32>(node.height));
            mix(node.user_data);
        }
        return value;
    }
};
}

// Reference layouts use input slots for leaves and left-first postorder for internal nodes.
TEST_CASE("bvh_grid_splits_preserve_index_order_inside_each_cell") {
    std::vector<Aabb> boxes;
    for (int i = 0; i < 8; ++i) {
        for (Vec3 p : {Vec3{16, 4, 0}, Vec3{0, 0, 0}, Vec3{16, 0, 0}, Vec3{0, 4, 0}})
            boxes.push_back({p, p + Vec3{1, 1, 1}});
    }
    // Balanced X then Y: cell offsets 1, 3, 2, 0, each with stride four.
    CHECK(BvhLayoutTest::hash(boxes) == 0xa3d575630d1401d2ull);
}

TEST_CASE("bvh_identical_boxes_split_into_contiguous_index_halves") {
    const std::vector<Aabb> boxes(16, Aabb{{0, 0, 0}, {1, 1, 1}});
    CHECK(BvhLayoutTest::hash(boxes) == 0xb30a4b85b5b49cb9ull);
}

TEST_CASE("bvh_depth_limit_median_breaks_centre_ties_on_both_sides") {
    std::vector<Aabb> boxes;
    const auto point = [&](f32 x) { boxes.push_back({{x, 0, 0}, {x, 0, 0}}); };
    for (int x : {2, 1, 0, 1, 1, 0, 2, 1}) point(std::ldexp(static_cast<f32>(x), -122));
    // Each outlier sits alone above the first bin. After 48 right leaves the balanced
    // subtree must visit 2,5,1,3 | 4,7,0,6, including a tie across the median.
    for (int e = -115; e <= 120; e += 5) point(std::ldexp(1.0f, e));
    CHECK(BvhLayoutTest::hash(boxes) == 0x9b2202fc03bb7492ull);
}

namespace {

constexpr f32 inf = std::numeric_limits<f32>::infinity();

// The brute-force reference reads only the tree's reported fat bounds, so it checks queries
// against what the tree promises, and a separate check ties the fat bounds to the tight inputs.
struct World {
    Bvh tree;
    std::vector<ProxyId> live;
    std::vector<Aabb> tight;
    f32 half_size_m;
    test::MathRandom random;

    World(u32 seed, f32 half_size, BvhConfig config = {})
        : tree(config), half_size_m(half_size), random(seed) {}

    f32 unit() { return random.next_f32_unit(); }
    f32 range(f32 low, f32 high) { return low + (high - low) * unit(); }

    Aabb random_box() {
        const Vec3 centre{range(-half_size_m, half_size_m), range(-half_size_m, half_size_m),
                          range(-half_size_m, half_size_m)};
        // One box in eight is flat or a point: zero-size axes are valid and must stay queryable.
        const u32 kind = random.next_u32() % 8;
        Vec3 extent{range(0.0f, 3.0f), range(0.0f, 3.0f), range(0.0f, 3.0f)};
        if (kind == 0) extent = {0, 0, 0};
        if (kind == 1) extent.y = 0;
        return {centre - extent, centre + extent};
    }

    void remember(ProxyId id, const Aabb& box) {
        if (tight.size() <= id) tight.resize(id + 1);
        tight[id] = box;
    }

    void add() {
        const Aabb box = random_box();
        const ProxyId id = tree.insert(box, 7000u + tree.proxy_count());
        remember(id, box);
        live.push_back(id);
    }

    void remove_random() {
        if (live.empty()) return;
        const usize slot = random.next_u32() % live.size();
        tree.remove(live[slot]);
        live[slot] = live.back();
        live.pop_back();
    }

    void move_random() {
        if (live.empty()) return;
        const ProxyId id = live[random.next_u32() % live.size()];
        const Aabb old_box = tight[id];
        Vec3 step{range(-1, 1), range(-1, 1), range(-1, 1)};
        // Mostly small steps that stay inside the fat box, sometimes a jump across the world.
        if (random.next_u32() % 10 == 0) step = step * (half_size_m * 0.5f);
        if (random.next_u32() % 4 != 0) step = step * 0.1f;
        const Aabb box{old_box.min_m + step, old_box.max_m + step};
        tree.move(id, box, step);
        remember(id, box);
    }

    void build_from_scratch(u32 count) {
        std::vector<Aabb> boxes;
        boxes.reserve(count);
        for (u32 i = 0; i < count; ++i) boxes.push_back(random_box());
        tree.build(boxes);
        live.clear();
        tight = boxes;
        for (u32 i = 0; i < count; ++i) live.push_back(i);
    }

    void random_op() {
        const u32 op = random.next_u32() % 8;
        if (op < 2 || live.empty()) {
            add();
        } else if (op < 4) {
            remove_random();
        } else {
            move_random();
        }
    }
};

std::vector<ProxyId> sorted(std::vector<ProxyId> ids) {
    std::sort(ids.begin(), ids.end());
    return ids;
}

void check_fat_encloses_tight(const World& world) {
    for (const ProxyId id : world.live) {
        const Aabb& fat = world.tree.fat_bounds(id);
        const Aabb& box = world.tight[id];
        REQUIRE(fat.min_m.x <= box.min_m.x);
        REQUIRE(fat.min_m.y <= box.min_m.y);
        REQUIRE(fat.min_m.z <= box.min_m.z);
        REQUIRE(fat.max_m.x >= box.max_m.x);
        REQUIRE(fat.max_m.y >= box.max_m.y);
        REQUIRE(fat.max_m.z >= box.max_m.z);
    }
}

void check_overlap_queries(World& world, u32 query_count) {
    for (u32 q = 0; q < query_count; ++q) {
        Aabb box = world.random_box();
        const f32 scale = q % 4 == 0 ? 8.0f : 1.0f;
        box = {box.min_m * scale, box.max_m * scale};
        std::vector<ProxyId> found;
        world.tree.query_overlap(box, [&](ProxyId id, u64 user) {
            CHECK(user == world.tree.user_data(id));
            found.push_back(id);
            return true;
        });
        std::vector<ProxyId> expected;
        for (const ProxyId id : world.live) {
            if (overlaps(world.tree.fat_bounds(id), box)) expected.push_back(id);
        }
        REQUIRE(sorted(found) == sorted(expected));
    }
}

Ray random_ray(World& world) {
    Vec3 origin{world.range(-world.half_size_m, world.half_size_m),
                world.range(-world.half_size_m, world.half_size_m),
                world.range(-world.half_size_m, world.half_size_m)};
    Vec3 direction{world.range(-1, 1), world.range(-1, 1), world.range(-1, 1)};
    const u32 kind = world.random.next_u32() % 5;
    if (kind == 0 && !world.live.empty()) {
        // Axis-parallel ray that starts on a face plane of a real box, the 0 * infinity case.
        const Aabb& box = world.tree.fat_bounds(world.live[world.random.next_u32() % world.live.size()]);
        origin = {box.min_m.x, (box.min_m.y + box.max_m.y) * 0.5f, box.max_m.z};
        direction = {0, 1, 0};
        if (world.random.next_u32() % 2 == 0) direction = {0, 0, -1};
    } else if (kind == 1) {
        direction = {0, 0, world.unit() < 0.5f ? 1.0f : -1.0f};
        origin.x = std::floor(origin.x);
        origin.y = std::floor(origin.y);
    }
    if (length_squared(direction) < 1.0e-4f) direction = {1, 0, 0};
    return {origin, normalize(direction)};
}

void check_ray_queries(World& world, u32 query_count) {
    for (u32 q = 0; q < query_count; ++q) {
        const Ray ray = random_ray(world);
        const f32 max_m = q % 3 == 0 ? world.range(0.0f, world.half_size_m) : inf;

        std::vector<ProxyId> found;
        world.tree.query_ray(ray, max_m, [&](ProxyId id, u64, f32 hit_m) {
            REQUIRE(hit_m <= max_m);
            found.push_back(id);
            return max_m;
        });
        std::vector<ProxyId> expected;
        std::optional<f32> nearest_m;
        for (const ProxyId id : world.live) {
            const auto hit = ray_hit_distance_m(ray, world.tree.fat_bounds(id));
            if (!hit || *hit > max_m) continue;
            expected.push_back(id);
            if (!nearest_m || *hit < *nearest_m) nearest_m = *hit;
        }
        REQUIRE(sorted(found) == sorted(expected));

        // Clipping to each hit must still find the nearest one, and visit no more than all.
        std::optional<f32> clipped_m;
        u32 visits = 0;
        world.tree.query_ray(ray, max_m, [&](ProxyId, u64, f32 hit_m) {
            ++visits;
            if (!clipped_m || hit_m < *clipped_m) clipped_m = hit_m;
            return hit_m;
        });
        REQUIRE(clipped_m.has_value() == nearest_m.has_value());
        if (nearest_m) REQUIRE(*clipped_m == *nearest_m);
        REQUIRE(visits <= expected.size());

        u32 stop_visits = 0;
        world.tree.query_ray(ray, max_m, [&](ProxyId, u64, f32) {
            ++stop_visits;
            return ray_stop;
        });
        REQUIRE(stop_visits == (expected.empty() ? 0u : 1u));
    }
}

Mat4x4 random_view(World& world) {
    // Camera basis columns as in test_geometry.cpp: x_view = r . (p - e), z_view = b . (p - e).
    const Vec3 eye{world.range(-world.half_size_m, world.half_size_m),
                   world.range(-world.half_size_m, world.half_size_m),
                   world.range(-world.half_size_m, world.half_size_m)};
    const Vec3 forward = normalize(Vec3{world.range(-1, 1), world.range(-0.6f, 0.6f), world.range(-1, 1) + 0.01f});
    const Vec3 right = normalize(cross(forward, Vec3{0, 1, 0}));
    const Vec3 up = cross(right, forward);
    const Vec3 back = -forward;
    return Mat4x4{{{right.x, up.x, back.x, 0},
                   {right.y, up.y, back.y, 0},
                   {right.z, up.z, back.z, 0},
                   {-dot(right, eye), -dot(up, eye), -dot(back, eye), 1}}};
}

void check_frustum_queries(World& world, u32 query_count) {
    for (u32 q = 0; q < query_count; ++q) {
        const f32 fov = world.range(0.3f, 2.2f);
        // Both clip conventions and both far-plane forms, so every plane path is checked.
        const ClipConvention convention = q % 2 == 0 ? ClipConvention::vulkan : ClipConvention::metal;
        const f32 aspect = world.range(0.5f, 2.0f);
        const f32 near_m = world.range(0.1f, 3.0f);
        const Mat4x4 projection =
            q % 4 < 2 ? perspective_reversed_z_infinite(fov, aspect, near_m, convention)
                      : perspective_reversed_z(fov, aspect, near_m,
                                               near_m + world.range(5.0f, world.half_size_m + 10.0f),
                                               convention);
        const auto frustum = Frustum::from_view_projection(projection * random_view(world), convention);
        REQUIRE(frustum.has_value());
        std::vector<ProxyId> found;
        world.tree.query_frustum(*frustum, [&](ProxyId id, u64) {
            found.push_back(id);
            return true;
        });
        std::vector<ProxyId> expected;
        for (const ProxyId id : world.live) {
            if (classify(*frustum, world.tree.fat_bounds(id)) != FrustumRelation::outside) {
                expected.push_back(id);
            }
        }
        REQUIRE(sorted(found) == sorted(expected));
    }
}

void check_all(World& world, u32 query_count) {
    REQUIRE(world.tree.validate());
    REQUIRE(world.tree.proxy_count() == world.live.size());
    check_fat_encloses_tight(world);
    check_overlap_queries(world, query_count);
    check_ray_queries(world, query_count);
    check_frustum_queries(world, query_count);
}

}

TEST_CASE("bvh_empty_tree_answers_every_query_with_nothing") {
    Bvh tree;
    CHECK(tree.validate());
    CHECK(tree.proxy_count() == 0);
    const BvhStats stats = tree.stats();
    CHECK(stats.node_count == 0);
    CHECK(stats.height == 0);
    CHECK(stats.sah_cost_m2 == 0.0);
    u32 calls = 0;
    tree.query_overlap(Aabb{{-1, -1, -1}, {1, 1, 1}}, [&](ProxyId, u64) { ++calls; return true; });
    tree.query_ray(Ray{{0, 0, 0}, {1, 0, 0}}, inf, [&](ProxyId, u64, f32) { ++calls; return inf; });
    const auto frustum = Frustum::from_view_projection(
        perspective_reversed_z_infinite(1.0f, 1.0f, 0.5f, ClipConvention::vulkan),
        ClipConvention::vulkan);
    REQUIRE(frustum.has_value());
    tree.query_frustum(*frustum, [&](ProxyId, u64) { ++calls; return true; });
    CHECK(calls == 0);
    CHECK(tree.root_bounds().min_m.x > tree.root_bounds().max_m.x);
    tree.build({});
    CHECK(tree.validate());
    CHECK_FALSE(tree.is_proxy(0));
}

TEST_CASE("bvh_one_proxy_is_the_root_and_removal_empties_the_tree") {
    Bvh tree({0.0f, 2.0f});
    const ProxyId id = tree.insert(Aabb{{1, 1, 1}, {2, 2, 2}}, 42);
    CHECK(tree.is_proxy(id));
    CHECK(tree.user_data(id) == 42);
    CHECK(tree.validate());
    CHECK(tree.stats().height == 0);
    CHECK(tree.stats().node_count == 1);
    CHECK(tree.stats().sah_cost_ratio == 0.0);
    u32 calls = 0;
    tree.query_overlap(Aabb{{2, 2, 2}, {3, 3, 3}}, [&](ProxyId hit, u64 user) {
        CHECK(hit == id);
        CHECK(user == 42);
        ++calls;
        return true;
    });
    CHECK(calls == 1);
    tree.query_overlap(Aabb{{2.01f, 2, 2}, {3, 3, 3}}, [&](ProxyId, u64) { ++calls; return true; });
    CHECK(calls == 1);
    tree.remove(id);
    CHECK_FALSE(tree.is_proxy(id));
    CHECK(tree.validate());
    CHECK(tree.stats().node_count == 0);
    CHECK(tree.insert(Aabb{{0, 0, 0}, {1, 1, 1}}) == id);
    CHECK(tree.validate());
}

TEST_CASE("bvh_proxy_ids_stay_stable_and_freed_slots_are_reused") {
    Bvh tree({0.0f, 0.0f});
    std::vector<ProxyId> ids;
    std::vector<Aabb> boxes;
    for (u32 i = 0; i < 64; ++i) {
        const f32 x = static_cast<f32>(i);
        boxes.push_back({{x, 0, 0}, {x + 0.5f, 1, 1}});
        ids.push_back(tree.insert(boxes.back(), i));
    }
    for (u32 i = 0; i < 64; i += 2) tree.remove(ids[i]);
    REQUIRE(tree.validate());
    for (u32 i = 1; i < 64; i += 2) {
        REQUIRE(tree.is_proxy(ids[i]));
        CHECK(tree.user_data(ids[i]) == i);
        CHECK(tree.fat_bounds(ids[i]).min_m == boxes[i].min_m);
    }
    const u32 nodes_before = tree.stats().node_count;
    std::vector<ProxyId> again;
    for (u32 i = 0; i < 32; ++i) again.push_back(tree.insert(boxes[i], 1000 + i));
    REQUIRE(tree.validate());
    // Each insert into a non-empty tree takes a leaf and a parent, so 32 inserts add 64 nodes.
    CHECK(tree.stats().node_count == nodes_before + 32 + 32);
    std::vector<ProxyId> distinct = again;
    std::sort(distinct.begin(), distinct.end());
    CHECK(std::adjacent_find(distinct.begin(), distinct.end()) == distinct.end());
    for (const ProxyId id : again) CHECK(tree.is_proxy(id));
    // A leaf moves without changing slot.
    for (u32 i = 1; i < 64; i += 2) {
        tree.move(ids[i], Aabb{{0, 100.0f + static_cast<f32>(i), 0}, {1, 101.0f + static_cast<f32>(i), 1}});
        REQUIRE(tree.is_proxy(ids[i]));
        CHECK(tree.user_data(ids[i]) == i);
    }
    CHECK(tree.validate());
}

TEST_CASE("bvh_move_inside_fat_bounds_changes_nothing_and_a_jump_reinserts") {
    Bvh tree({0.5f, 2.0f});
    const Aabb box{{0, 0, 0}, {1, 1, 1}};
    const ProxyId a = tree.insert(box);
    (void)tree.insert(Aabb{{10, 0, 0}, {11, 1, 1}});
    const Aabb before = tree.fat_bounds(a);
    CHECK_FALSE(tree.move(a, Aabb{{0.25f, 0, 0}, {1.25f, 1, 1}}));
    CHECK(tree.fat_bounds(a).min_m == before.min_m);
    CHECK(tree.fat_bounds(a).max_m == before.max_m);
    CHECK(tree.move(a, Aabb{{5, 0, 0}, {6, 1, 1}}, Vec3{1, 0, 0}));
    // Margin 0.5 plus a stretch of 2 x 1 m along +x, and no stretch the other way.
    CHECK(tree.fat_bounds(a).min_m.x == 4.5f);
    CHECK(tree.fat_bounds(a).max_m.x == 8.5f);
    CHECK(tree.validate());
    // A box that shrank far below its fat bounds is refit instead of kept.
    Bvh loose({1.0f, 0.0f});
    const ProxyId b = loose.insert(Aabb{{0, 0, 0}, {50, 50, 50}});
    (void)loose.insert(Aabb{{100, 0, 0}, {101, 1, 1}});
    CHECK(loose.move(b, Aabb{{20, 20, 20}, {21, 21, 21}}));
    CHECK(loose.fat_bounds(b).max_m.x == 22.0f);
}

TEST_CASE("bvh_degenerate_boxes_are_found_by_every_query") {
    Bvh tree({0.0f, 0.0f});
    const ProxyId point = tree.insert(Aabb{{1, 2, 3}, {1, 2, 3}});
    const ProxyId sheet = tree.insert(Aabb{{-4, 0, -4}, {4, 0, 4}});
    const ProxyId line = tree.insert(Aabb{{0, -4, 0}, {0, 4, 0}});
    REQUIRE(tree.validate());

    std::vector<ProxyId> found;
    tree.query_overlap(Aabb{{1, 2, 3}, {1, 2, 3}}, [&](ProxyId id, u64) { found.push_back(id); return true; });
    CHECK(sorted(found) == std::vector<ProxyId>{point});

    // Straight down through the sheet and the line's end cap at x = z = 0.
    found.clear();
    tree.query_ray(Ray{{0, 10, 0}, {0, -1, 0}}, inf, [&](ProxyId id, u64, f32) { found.push_back(id); return inf; });
    CHECK(sorted(found) == sorted({sheet, line}));

    // A ray along the sheet's plane touches it, and one just above misses.
    found.clear();
    tree.query_ray(Ray{{-10, 0, 0}, {1, 0, 0}}, inf, [&](ProxyId id, u64, f32) { found.push_back(id); return inf; });
    CHECK(sorted(found) == sorted({sheet, line}));
    found.clear();
    tree.query_ray(Ray{{-10, 0.5f, 0}, {1, 0, 0}}, inf, [&](ProxyId id, u64, f32) { found.push_back(id); return inf; });
    CHECK(sorted(found) == sorted({line}));
}

TEST_CASE("bvh_rays_parallel_to_faces_use_the_closed_slab") {
    Bvh tree({0.0f, 0.0f});
    const ProxyId box = tree.insert(Aabb{{0, 0, 0}, {1, 1, 1}});
    (void)tree.insert(Aabb{{3, 0, 0}, {4, 1, 1}});
    const auto hits = [&](Vec3 origin, Vec3 direction) {
        u32 count = 0;
        tree.query_ray(Ray{origin, direction}, inf, [&](ProxyId id, u64, f32) { count += id == box; return inf; });
        return count;
    };
    CHECK(hits({-1, 0, 0.5f}, {1, 0, 0}) == 1);
    CHECK(hits({-1, 1, 1}, {1, 0, 0}) == 1);
    CHECK(hits({-1, 1.0001f, 0.5f}, {1, 0, 0}) == 0);
    CHECK(hits({-1, 0.5f, -0.0f}, {1, 0, 0}) == 1);
    CHECK(hits({0.5f, -2, 0.5f}, {0, 1, 0}) == 1);
    CHECK(hits({0.5f, -2, 1.5f}, {0, 1, 0}) == 0);
    CHECK(hits({2, 0.5f, 0.5f}, {-1, 0, 0}) == 1);
    CHECK(hits({2, 0.5f, 0.5f}, {1, 0, 0}) == 0);
}

TEST_CASE("bvh_ray_max_distance_limits_candidates") {
    Bvh tree({0.0f, 0.0f});
    (void)tree.insert(Aabb{{5, -1, -1}, {6, 1, 1}});
    u32 count = 0;
    const Ray ray{{0, 0, 0}, {1, 0, 0}};
    tree.query_ray(ray, 4.9f, [&](ProxyId, u64, f32) { ++count; return inf; });
    CHECK(count == 0);
    tree.query_ray(ray, 5.0f, [&](ProxyId, u64, f32) { ++count; return inf; });
    CHECK(count == 1);
}

// Strictly contained siblings cannot suppress a separating plane on the other branch.
TEST_CASE("bvh_frustum_keeps_contact_and_stops_on_the_first_rejected_visit") {
    const auto frustum = Frustum::from_view_projection(mat4x4_identity);
    REQUIRE(frustum.has_value());
    Bvh tree({.margin_m = 0});
    for (i32 i = -8; i <= 8; ++i) {
        const f32 x = static_cast<f32>(i) / 4;
        (void)tree.insert({{x, 0, 0.5f}, {x, 0, 0.5f}}, static_cast<u64>(i + 8));
    }
    std::vector<u64> hits;
    tree.query_frustum(*frustum, [&](ProxyId, u64 user) {
        hits.push_back(user);
        return true;
    });
    std::ranges::sort(hits);
    CHECK(hits == std::vector<u64>{4, 5, 6, 7, 8, 9, 10, 11, 12});
    usize calls = 0;
    tree.query_frustum(*frustum, [&](ProxyId, u64) { return ++calls < 3; });
    CHECK(calls == 3);
}

TEST_CASE("bvh_overlap_query_stops_when_the_callback_returns_false") {
    Bvh tree;
    for (u32 i = 0; i < 20; ++i) (void)tree.insert(Aabb{{0, 0, 0}, {1, 1, 1}});
    u32 calls = 0;
    tree.query_overlap(Aabb{{0, 0, 0}, {1, 1, 1}}, [&](ProxyId, u64) { return ++calls < 3; });
    CHECK(calls == 3);
}

TEST_CASE("bvh_stats_report_height_nodes_and_sah_cost") {
    Bvh tree({0.0f, 0.0f});
    (void)tree.insert(Aabb{{0, 0, 0}, {1, 1, 1}});
    (void)tree.insert(Aabb{{2, 0, 0}, {3, 1, 1}});
    BvhStats stats = tree.stats();
    CHECK(stats.proxy_count == 2);
    CHECK(stats.node_count == 3);
    CHECK(stats.height == 1);
    // Root is 3 x 1 x 1: 2 * (3 + 1 + 3) = 14 m^2, and it is the only internal node.
    CHECK(stats.sah_cost_m2 == doctest::Approx(14.0));
    CHECK(stats.sah_cost_ratio == doctest::Approx(1.0));
    (void)tree.insert(Aabb{{0, 2, 0}, {1, 3, 1}});
    stats = tree.stats();
    CHECK(stats.node_count == 5);
    CHECK(stats.height == 2);
    CHECK(stats.sah_cost_ratio > 1.0);
}

TEST_CASE("bvh_rotations_keep_a_sorted_insert_sequence_shallow") {
    // Boxes inserted in sorted order are the worst case for a tree without rotations.
    Bvh tree({0.0f, 0.0f});
    constexpr u32 count = 4096;
    for (u32 i = 0; i < count; ++i) {
        const f32 x = static_cast<f32>(i) * 2.0f;
        (void)tree.insert(Aabb{{x, 0, 0}, {x + 1, 1, 1}});
    }
    REQUIRE(tree.validate());
    CHECK(tree.stats().height <= 40);
}

TEST_CASE("bvh_bulk_build_keeps_index_ids_and_user_data") {
    World world(5, 50.0f);
    world.build_from_scratch(1000);
    for (u32 i = 0; i < 1000; ++i) {
        REQUIRE(world.tree.is_proxy(i));
        CHECK(world.tree.user_data(i) == i);
    }
    CHECK(world.tree.stats().node_count == 1999);
    CHECK(world.tree.validate());
    std::vector<Aabb> boxes(3, Aabb{{0, 0, 0}, {1, 1, 1}});
    const std::vector<u64> users{9, 8, 7};
    world.tree.build(boxes, users);
    CHECK(world.tree.user_data(2) == 7);
    CHECK(world.tree.validate());
}

TEST_CASE("bvh_bulk_build_survives_identical_and_collinear_boxes") {
    Bvh tree({0.0f, 0.0f});
    std::vector<Aabb> boxes(500, Aabb{{1, 1, 1}, {2, 2, 2}});
    tree.build(boxes);
    CHECK(tree.validate());
    CHECK(tree.stats().height < 40);
    boxes.clear();
    for (u32 i = 0; i < 2000; ++i) {
        // Geometric spacing makes every binned split peel off a few boxes at a time.
        const f32 x = std::ldexp(1.0f, static_cast<int>(i % 60)) + static_cast<f32>(i) * 1.0e-3f;
        boxes.push_back({{x, 0, 0}, {x, 0, 0}});
    }
    tree.build(boxes);
    CHECK(tree.validate());
    u32 count = 0;
    tree.query_overlap(Aabb{{-1, -1, -1}, {1e30f, 1, 1}}, [&](ProxyId, u64) { ++count; return true; });
    CHECK(count == 2000);
}

TEST_CASE("bvh_fuzz_checks_invariants_after_every_operation") {
    for (const u32 seed : {1u, 2u, 3u}) {
        World world(seed, 12.0f, BvhConfig{0.2f, 2.0f});
        for (u32 op = 0; op < 3000; ++op) {
            world.random_op();
            REQUIRE(world.tree.validate());
            REQUIRE(world.tree.proxy_count() == world.live.size());
            if (op % 100 == 99) check_all(world, 6);
        }
        while (!world.live.empty()) {
            world.remove_random();
            REQUIRE(world.tree.validate());
        }
        CHECK(world.tree.stats().node_count == 0);
    }
}

TEST_CASE("bvh_queries_match_brute_force_after_build_and_after_edits") {
    for (const u32 count : {1u, 2u, 3u, 10u, 100u, 1000u, 10000u, 100000u}) {
        const f32 half_size_m = 4.0f * std::cbrt(static_cast<f32>(count)) + 2.0f;
        const u32 queries = count >= 10000 ? 12 : 40;
        {
            World world(100 + count, half_size_m);
            world.build_from_scratch(count);
            check_all(world, queries);
            for (u32 op = 0; op < std::min(count, 20000u); ++op) world.random_op();
            check_all(world, queries);
        }
        if (count <= 10000) {
            World world(200 + count, half_size_m);
            for (u32 i = 0; i < count; ++i) world.add();
            check_all(world, queries);
            for (u32 op = 0; op < count; ++op) world.random_op();
            check_all(world, queries);
        }
    }
}

TEST_CASE("bvh_ray_clipping_to_a_hit_skips_every_farther_box") {
    Bvh tree({0.0f, 0.0f});
    for (u32 i = 0; i < 32; ++i) {
        const f32 x = 5.0f + 3.0f * static_cast<f32>((i * 7) % 32);
        (void)tree.insert(Aabb{{x, -1, -1}, {x + 1, 1, 1}}, i);
    }
    u32 visits = 0;
    f32 nearest_m = inf;
    tree.query_ray(Ray{{0, 0, 0}, {1, 0, 0}}, inf, [&](ProxyId, u64, f32 hit_m) {
        ++visits;
        nearest_m = std::min(nearest_m, hit_m);
        return hit_m;
    });
    CHECK(visits == 1);
    CHECK(nearest_m == 5.0f);
}

TEST_CASE("bvh_arguments_that_refer_into_the_tree_survive_reallocation") {
    // A one-node tree has a one-node array, so the next allocation moves it.
    Bvh tree({0.25f, 0.0f});
    const ProxyId first = tree.insert(Aabb{{1, 2, 3}, {4, 5, 6}}, 1);
    const ProxyId second = tree.insert(tree.fat_bounds(first), 2);
    REQUIRE(tree.validate());
    CHECK(tree.fat_bounds(second).min_m == Vec3{0.5f, 1.5f, 2.5f});
    CHECK(tree.fat_bounds(second).max_m == Vec3{4.5f, 5.5f, 6.5f});

    CHECK(tree.move(first, tree.fat_bounds(second)));
    CHECK(tree.fat_bounds(first).min_m == Vec3{0.25f, 1.25f, 2.25f});
    CHECK(tree.validate());

    // build() rewrites the array it reads from.
    Bvh single({0.25f, 0.0f});
    const ProxyId only = single.insert(Aabb{{1, 2, 3}, {4, 5, 6}}, 9);
    single.build(std::span<const Aabb>(&single.fat_bounds(only), 1));
    REQUIRE(single.validate());
    CHECK(single.fat_bounds(0).min_m == Vec3{0.5f, 1.5f, 2.5f});
    CHECK(single.fat_bounds(0).max_m == Vec3{4.5f, 5.5f, 6.5f});
}

TEST_CASE("bvh_boxes_at_the_f32_limits_never_overflow_the_cost") {
    for (const f32 extent_m : {1.0e20f, 1.0e30f, 3.0e38f}) {
        Bvh tree({0.0f, 0.0f});
        const Aabb huge{{-extent_m, -extent_m, -extent_m}, {extent_m, extent_m, extent_m}};
        for (u32 i = 0; i < 4; ++i) (void)tree.insert(huge, i);
        for (u32 i = 0; i < 60; ++i) {
            const f32 x = (static_cast<f32>(i) - 30.0f) * 0.01f * extent_m;
            (void)tree.insert(Aabb{{x, x, x}, {x, x, x}}, 100 + i);
        }
        REQUIRE(tree.validate());
        u32 count = 0;
        tree.query_overlap(huge, [&](ProxyId, u64) { ++count; return true; });
        CHECK(count == 64);
        CHECK(std::isfinite(tree.stats().sah_cost_m2));

        std::vector<Aabb> boxes(40, huge);
        tree.build(boxes);
        CHECK(tree.validate());
    }
    // Near the limit a margin must not push a bound to infinity.
    Bvh tree({1.0e30f, 2.0f});
    const f32 big = std::numeric_limits<f32>::max();
    const ProxyId id = tree.insert(Aabb{{-big, -big, -big}, {big, big, big}});
    CHECK(tree.move(id, Aabb{{0, 0, 0}, {big, 1, 1}}, Vec3{big, 0, 0}));
    CHECK(tree.validate());
}

TEST_CASE("bvh_bulk_build_handles_centres_closer_than_the_f32_normal_range") {
    const f32 tiny = std::ldexp(1.0f, -126);
    std::vector<Aabb> boxes;
    for (const f32 x : {0.0f, tiny, 2.0f * tiny, 0.0f, tiny, 2.0f * tiny, 4.0f * tiny, 0.0f}) {
        boxes.push_back({{x, 0, 0}, {x, 0, 0}});
    }
    Bvh tree({0.0f, 0.0f});
    tree.build(boxes);
    REQUIRE(tree.validate());
    u32 count = 0;
    tree.query_overlap(Aabb{{0, 0, 0}, {tiny, 0, 0}}, [&](ProxyId, u64) { ++count; return true; });
    CHECK(count == 5);
    // The smallest subnormal step must separate boxes too.
    boxes.clear();
    for (u32 i = 0; i < 20; ++i) {
        const f32 x = std::numeric_limits<f32>::denorm_min() * static_cast<f32>(i);
        boxes.push_back({{x, 0, 0}, {x, 0, 0}});
    }
    tree.build(boxes);
    CHECK(tree.validate());
}

TEST_CASE("bvh_ray_with_a_subnormal_direction_component_still_hits") {
    Bvh tree({0.0f, 0.0f});
    const f32 d = std::numeric_limits<f32>::denorm_min();
    (void)tree.insert(Aabb{{d, 1, 0}, {d, 1, 0}}, 1);
    (void)tree.insert(Aabb{{50, 50, 50}, {51, 51, 51}}, 2);
    (void)tree.insert(Aabb{{-51, 50, 50}, {-50, 51, 51}}, 3);
    const Ray ray{{0, 0, 0}, {d, 1, 0}};
    for (const f32 max_m : {inf, 2.0f, 1.0f}) {
        std::vector<u64> found;
        tree.query_ray(ray, max_m, [&](ProxyId, u64 user, f32) { found.push_back(user); return max_m; });
        REQUIRE(found == std::vector<u64>{1});
    }
}
