#pragma once

#include "cogitar/base/assert.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/vec.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

namespace hx::math {

namespace detail {
// The tree has already validated its bounds. Only straddling planes can cut a child.
bool narrow_frustum(const Frustum& frustum, const Aabb& box_m, u32& planes) noexcept;
}

// A bounding-volume tree of axis-aligned boxes in metres, shared by culling, broadphase and tools.
//
// A proxy is one leaf. Its ProxyId is the leaf's slot in the single node array, so it stays valid
// until remove() and is reused afterwards. Rotations relink nodes and never move a leaf's slot.
// Stored bounds are "fat": the caller's box grown by margin_m, so small motions need no tree edit.
// Queries test the fat bounds, so they return a superset of what the tight boxes would; callers
// run their own exact test on each candidate.
//
// Not thread safe for writers. Any number of threads may run queries on an unchanged tree.
using ProxyId = u32;
inline constexpr ProxyId invalid_proxy = 0xffffffffu;

struct BvhConfig {
    // Growth of a stored box on every side, in metres.
    f32 margin_m = 0.1f;
    // A moved proxy's box is also stretched along its displacement by this factor, so a body that
    // keeps moving the same way stays inside its box for several steps.
    f32 displacement_multiplier = 2.0f;
};

struct BvhStats {
    u32 proxy_count;
    u32 node_count;
    // Leaf = 0. Zero for an empty tree.
    u32 height;
    // Sum of internal-node surface areas, the quantity SAH insertion and rotation minimise.
    f64 sah_cost_m2;
    // sah_cost_m2 divided by the root's surface area. Zero if the root is a leaf or absent.
    f64 sah_cost_ratio;
};

// Ray callbacks return the new maximum hit distance in metres. A negative value stops the query.
// Returning the hit distance clips to the nearest hit; returning max_distance_m leaves it as it is.
inline constexpr f32 ray_stop = -1.0f;

class Bvh {
public:
    explicit Bvh(BvhConfig config = {}) noexcept;

    [[nodiscard]] const BvhConfig& config() const noexcept { return config_; }

    // Drops every proxy and keeps the node storage.
    void clear() noexcept;
    void reserve_proxies(u32 proxy_count);

    // Bulk build with a binned surface-area heuristic. Replaces all proxies: proxy i is bounds[i]
    // grown by the margin, and its user data is user_data[i], or i when user_data is empty.
    void build(std::span<const Aabb> bounds_m, std::span<const u64> user_data = {});

    [[nodiscard]] ProxyId insert(const Aabb& bounds_m, u64 user_data = 0);
    void remove(ProxyId proxy);
    // Returns true if the tree changed. A box still inside its fat bounds, and not far smaller
    // than them, is left alone so that most moves cost one comparison.
    bool move(ProxyId proxy, const Aabb& bounds_m, Vec3 displacement_m = {0, 0, 0});

    [[nodiscard]] bool is_proxy(ProxyId proxy) const noexcept;
    [[nodiscard]] const Aabb& fat_bounds(ProxyId proxy) const noexcept;
    [[nodiscard]] u64 user_data(ProxyId proxy) const noexcept;
    [[nodiscard]] u32 proxy_count() const noexcept { return proxy_count_; }
    // Bounds of everything, or an inverted empty box for an empty tree.
    [[nodiscard]] Aabb root_bounds() const noexcept;

    // Calls visit(ProxyId, u64 user_data) -> bool for each proxy whose fat bounds touch the box.
    // Returning false ends the query.
    template <class Visit>
    void query_overlap(const Aabb& bounds_m, Visit&& visit) const;

    // Calls visit(ProxyId, u64 user_data, f32 fat_hit_distance_m) -> f32 for each proxy whose fat
    // bounds the ray hits within max_distance_m, nearest-looking child first. See ray_stop.
    // The direction must be a unit vector (the geometry.hpp contract).
    template <class Visit>
    void query_ray(const Ray& ray, f32 max_distance_m, Visit&& visit) const;

    // Calls visit(ProxyId, u64 user_data) -> bool for each proxy whose fat bounds are not outside
    // the frustum. Subtrees wholly inside are reported without further tests.
    template <class Visit>
    void query_frustum(const Frustum& frustum, Visit&& visit) const;

    [[nodiscard]] BvhStats stats() const noexcept;

    // True if every structural invariant holds: parent and child links agree, each internal box
    // is exactly the union of its children, heights are consistent, and the free list plus the
    // live nodes cover the array exactly once. Cost is linear, for tests and debug checks.
    [[nodiscard]] bool validate() const noexcept;

private:
    friend struct BvhLayoutTest;
    static constexpr u32 null_node = 0xffffffffu;

    // 48 bytes, so one node never straddles more than two cache lines and the box stays first.
    struct Node {
        Aabb box_m;
        // Parent for a live node, next free slot for a free one.
        u32 parent;
        u32 child1;
        u32 child2;
        // -1 for a free slot, 0 for a leaf.
        i32 height;
        u64 user_data;
    };
    static_assert(sizeof(Node) == 48);

    [[nodiscard]] bool is_leaf(const Node& node) const noexcept { return node.child1 == null_node; }

    u32 allocate_node();
    void free_node(u32 node);
    void insert_leaf(u32 leaf);
    void remove_leaf(u32 leaf);
    u32 find_best_sibling(const Aabb& box_m) const noexcept;
    void rotate(u32 node) noexcept;
    void swap_up(u32 down, u32 up) noexcept;
    void refit(u32 node) noexcept;
    u32 build_range(u32* items, u32* scratch, u32 count, u32 depth);
    void replace_child(u32 parent, u32 old_child, u32 new_child) noexcept;

    // Stack for traversal with room for any practical height inline and a heap spill beyond it.
    class Stack {
    public:
        void push(u32 node) {
            if (size_ < inline_.size()) {
                inline_[size_++] = node;
            } else {
                spill_.push_back(node);
                ++size_;
            }
        }
        u32 pop() noexcept {
            --size_;
            if (size_ >= inline_.size()) {
                const u32 node = spill_.back();
                spill_.pop_back();
                return node;
            }
            return inline_[size_];
        }
        [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    private:
        std::array<u32, 96> inline_;
        std::vector<u32> spill_;
        usize size_ = 0;
    };

    // Ray against a box with slack for f32 rounding, for interior nodes only. It never rejects a
    // box the exact test in geometry.hpp accepts. Returns the entry distance, or a negative value
    // on a miss.
    struct RaySetup {
        std::array<f64, 3> origin_m;
        std::array<f64, 3> inverse_direction;
        std::array<f64, 3> direction;
    };
    static f64 conservative_ray_entry_m(const RaySetup& ray, const Aabb& box_m,
                                       f64 max_distance_m) noexcept;

    static bool touches(const Aabb& a, const Aabb& b) noexcept {
        return a.min_m.x <= b.max_m.x && b.min_m.x <= a.max_m.x && a.min_m.y <= b.max_m.y &&
               b.min_m.y <= a.max_m.y && a.min_m.z <= b.max_m.z && b.min_m.z <= a.max_m.z;
    }

    BvhConfig config_;
    std::vector<Node> nodes_;
    u32 root_ = null_node;
    u32 free_head_ = null_node;
    u32 proxy_count_ = 0;
    u32 live_node_count_ = 0;
};

template <class Visit>
void Bvh::query_overlap(const Aabb& bounds_m, Visit&& visit) const {
    if (root_ == null_node) return;
    Stack stack;
    stack.push(root_);
    while (!stack.empty()) {
        const Node& node = nodes_[stack.pop()];
        if (!touches(node.box_m, bounds_m)) continue;
        if (is_leaf(node)) {
            const ProxyId id = static_cast<ProxyId>(&node - nodes_.data());
            if (!visit(id, node.user_data)) return;
        } else {
            stack.push(node.child1);
            stack.push(node.child2);
        }
    }
}

template <class Visit>
void Bvh::query_ray(const Ray& ray, f32 max_distance_m, Visit&& visit) const {
    HX_ASSERT(max_distance_m >= 0.0f);
    if (root_ == null_node) return;
    const Vec3 d = ray.unit_direction;
    // Zero stays zero: the slab test treats a parallel axis separately instead of using 1/0.
    const auto reciprocal = [](f32 v) { return v == 0.0f ? 0.0 : 1.0 / static_cast<f64>(v); };
    const RaySetup setup{
        {static_cast<f64>(ray.origin_m.x), static_cast<f64>(ray.origin_m.y),
         static_cast<f64>(ray.origin_m.z)},
        {reciprocal(d.x), reciprocal(d.y), reciprocal(d.z)},
        {static_cast<f64>(d.x), static_cast<f64>(d.y), static_cast<f64>(d.z)}};
    Stack stack;
    stack.push(root_);
    while (!stack.empty()) {
        const u32 index = stack.pop();
        const Node& node = nodes_[index];
        if (is_leaf(node)) {
            // The exact test decides, so a result never depends on the slack used above it.
            const auto hit_m = ray_hit_distance_m(ray, node.box_m);
            if (!hit_m || *hit_m > max_distance_m) continue;
            const f32 next_m = visit(index, node.user_data, *hit_m);
            if (next_m < 0.0f) return;
            if (next_m < max_distance_m) max_distance_m = next_m;
            continue;
        }
        const f64 entry1_m = conservative_ray_entry_m(setup, nodes_[node.child1].box_m,
                                                        static_cast<f64>(max_distance_m));
        const f64 entry2_m = conservative_ray_entry_m(setup, nodes_[node.child2].box_m,
                                                        static_cast<f64>(max_distance_m));
        const bool hit1 = entry1_m >= 0.0;
        const bool hit2 = entry2_m >= 0.0;
        if (hit1 && hit2) {
            // Nearer child is popped first, which tightens max_distance_m for the farther one.
            if (entry1_m <= entry2_m) {
                stack.push(node.child2);
                stack.push(node.child1);
            } else {
                stack.push(node.child1);
                stack.push(node.child2);
            }
        } else if (hit1) {
            stack.push(node.child1);
        } else if (hit2) {
            stack.push(node.child2);
        }
    }
}

template <class Visit>
void Bvh::query_frustum(const Frustum& frustum, Visit&& visit) const {
    if (root_ == null_node) return;
    struct Item {
        u32 node;
        u32 planes;
    };
    std::vector<Item> spill;
    std::array<Item, 96> inline_stack;
    usize size = 0;
    const auto push = [&](Item item) {
        if (size < inline_stack.size()) {
            inline_stack[size] = item;
        } else {
            spill.push_back(item);
        }
        ++size;
    };
    const auto pop = [&]() {
        --size;
        if (size >= inline_stack.size()) {
            const Item item = spill.back();
            spill.pop_back();
            return item;
        }
        return inline_stack[size];
    };
    push({root_, (1u << frustum.planes().size()) - 1u});
    while (size != 0) {
        Item item = pop();
        const Node& node = nodes_[item.node];
        if (item.planes && !detail::narrow_frustum(frustum, node.box_m, item.planes)) continue;
        if (is_leaf(node)) {
            if (!visit(item.node, node.user_data)) return;
        } else {
            push({node.child1, item.planes});
            push({node.child2, item.planes});
        }
    }
}

}
