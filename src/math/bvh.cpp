// Insertion and rotation follow Box2D src/dynamic_tree.c (b2FindBestSibling, b2RotateNodes) at
// 1b7aa84, MIT, rewritten for 3D boxes and a parent-linked node array.

#include "cogitar/math/bvh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

namespace hx::math {
namespace {

constexpr u32 bin_count = 16;
// Beyond this depth a SAH split that keeps peeling single boxes is abandoned for a median split,
// so the tree height stays near log2(n) for any input and a query stack rarely spills.
constexpr u32 sah_depth_limit = 48;

// Double throughout: a finite f32 box can span 6.8e38 m, whose squared area overflows f32 and
// turns every cost comparison into inf or NaN.
f64 half_area_m2(const Aabb& box_m) noexcept {
    const f64 dx = static_cast<f64>(box_m.max_m.x) - static_cast<f64>(box_m.min_m.x);
    const f64 dy = static_cast<f64>(box_m.max_m.y) - static_cast<f64>(box_m.min_m.y);
    const f64 dz = static_cast<f64>(box_m.max_m.z) - static_cast<f64>(box_m.min_m.z);
    return dx * dy + dy * dz + dz * dx;
}

Aabb merged(const Aabb& a, const Aabb& b) noexcept {
    return {min(a.min_m, b.min_m), max(a.max_m, b.max_m)};
}

f32 clamp_finite(f64 value_m) noexcept {
    constexpr f64 limit_m = static_cast<f64>(std::numeric_limits<f32>::max());
    return static_cast<f32>(std::clamp(value_m, -limit_m, limit_m));
}

// Computed wide and clamped so growing a box near the f32 limit never makes a bound infinite.
Aabb grown(const Aabb& box_m, f32 margin_m, Vec3 stretch_m = {0, 0, 0}) noexcept {
    const f64 m = static_cast<f64>(margin_m);
    const auto low = [&](f32 bound, f32 stretch) {
        return clamp_finite(static_cast<f64>(bound) - m + std::min(static_cast<f64>(stretch), 0.0));
    };
    const auto high = [&](f32 bound, f32 stretch) {
        return clamp_finite(static_cast<f64>(bound) + m + std::max(static_cast<f64>(stretch), 0.0));
    };
    return {{low(box_m.min_m.x, stretch_m.x), low(box_m.min_m.y, stretch_m.y),
             low(box_m.min_m.z, stretch_m.z)},
            {high(box_m.max_m.x, stretch_m.x), high(box_m.max_m.y, stretch_m.y),
             high(box_m.max_m.z, stretch_m.z)}};
}

bool encloses(const Aabb& outer, const Aabb& inner) noexcept {
    return outer.min_m.x <= inner.min_m.x && outer.min_m.y <= inner.min_m.y &&
           outer.min_m.z <= inner.min_m.z && inner.max_m.x <= outer.max_m.x &&
           inner.max_m.y <= outer.max_m.y && inner.max_m.z <= outer.max_m.z;
}

bool is_valid_box(const Aabb& box_m) noexcept {
    return is_finite(box_m.min_m) && is_finite(box_m.max_m) && box_m.min_m.x <= box_m.max_m.x &&
           box_m.min_m.y <= box_m.max_m.y && box_m.min_m.z <= box_m.max_m.z;
}

// Halving before adding keeps the centre finite for boxes that reach the f32 limits.
f64 centre_m(const Aabb& box_m, u32 index) noexcept {
    const auto pick = [&](Vec3 v) {
        return static_cast<f64>(index == 0 ? v.x : (index == 1 ? v.y : v.z));
    };
    return 0.5 * pick(box_m.min_m) + 0.5 * pick(box_m.max_m);
}

}

Bvh::Bvh(BvhConfig config) noexcept : config_(config) {
    HX_ASSERT(std::isfinite(config.margin_m) && config.margin_m >= 0.0f);
    HX_ASSERT(std::isfinite(config.displacement_multiplier) &&
              config.displacement_multiplier >= 0.0f);
}

void Bvh::clear() noexcept {
    nodes_.clear();
    root_ = null_node;
    free_head_ = null_node;
    proxy_count_ = 0;
    live_node_count_ = 0;
}

void Bvh::reserve_proxies(u32 proxy_count) {
    nodes_.reserve(static_cast<usize>(proxy_count) * 2);
}

u32 Bvh::allocate_node() {
    ++live_node_count_;
    if (free_head_ != null_node) {
        const u32 index = free_head_;
        Node& node = nodes_[index];
        HX_ASSERT(node.height == -1);
        free_head_ = node.parent;
        node = Node{{}, null_node, null_node, null_node, 0, 0};
        return index;
    }
    // An index equal to null_node would be taken for "no node", and the live count would wrap.
    HX_CHECK_MSG(nodes_.size() < null_node, "Bvh node capacity exhausted");
    nodes_.push_back(Node{{}, null_node, null_node, null_node, 0, 0});
    return static_cast<u32>(nodes_.size() - 1);
}

void Bvh::free_node(u32 index) {
    HX_ASSERT(index < nodes_.size() && nodes_[index].height != -1);
    HX_ASSERT(live_node_count_ > 0);
    Node& node = nodes_[index];
    node.parent = free_head_;
    node.child1 = null_node;
    node.child2 = null_node;
    node.height = -1;
    free_head_ = index;
    --live_node_count_;
}

void Bvh::replace_child(u32 parent, u32 old_child, u32 new_child) noexcept {
    Node& node = nodes_[parent];
    HX_ASSERT(node.child1 == old_child || node.child2 == old_child);
    (node.child1 == old_child ? node.child1 : node.child2) = new_child;
}

void Bvh::refit(u32 index) noexcept {
    Node& node = nodes_[index];
    HX_ASSERT(!is_leaf(node));
    const Node& a = nodes_[node.child1];
    const Node& b = nodes_[node.child2];
    node.box_m = merged(a.box_m, b.box_m);
    node.height = 1 + std::max(a.height, b.height);
}

// Candidate siblings are scored by the surface area the new parent adds to every ancestor, and a
// subtree is only entered while its lower bound can still beat the best cost found.
u32 Bvh::find_best_sibling(const Aabb& box_m) const noexcept {
    const f64 area_d = half_area_m2(box_m);
    u32 index = root_;
    if (is_leaf(nodes_[index])) return index;

    f64 area_base = half_area_m2(nodes_[index].box_m);
    f64 direct_cost = half_area_m2(merged(nodes_[index].box_m, box_m));
    f64 inherited_cost = 0.0;
    u32 best = index;
    f64 best_cost = direct_cost;
    constexpr f64 max_cost = std::numeric_limits<f64>::max();

    for (;;) {
        const Node& node = nodes_[index];
        const u32 child1 = node.child1;
        const u32 child2 = node.child2;

        const f64 cost = direct_cost + inherited_cost;
        if (cost < best_cost) {
            best = index;
            best_cost = cost;
        }
        inherited_cost += direct_cost - area_base;

        const Node& n1 = nodes_[child1];
        const Node& n2 = nodes_[child2];
        const bool leaf1 = is_leaf(n1);
        const bool leaf2 = is_leaf(n2);

        f64 lower1 = max_cost;
        const f64 direct1 = half_area_m2(merged(n1.box_m, box_m));
        f64 area1 = 0.0;
        if (leaf1) {
            const f64 cost1 = direct1 + inherited_cost;
            if (cost1 < best_cost) {
                best = child1;
                best_cost = cost1;
            }
        } else {
            area1 = half_area_m2(n1.box_m);
            // Either child1 is the sibling, or a descendant is and the new box adds its own area.
            lower1 = inherited_cost + direct1 + std::min(area_d - area1, 0.0);
        }

        f64 lower2 = max_cost;
        const f64 direct2 = half_area_m2(merged(n2.box_m, box_m));
        f64 area2 = 0.0;
        if (leaf2) {
            const f64 cost2 = direct2 + inherited_cost;
            if (cost2 < best_cost) {
                best = child2;
                best_cost = cost2;
            }
        } else {
            area2 = half_area_m2(n2.box_m);
            lower2 = inherited_cost + direct2 + std::min(area_d - area2, 0.0);
        }

        if (leaf1 && leaf2) break;
        if (best_cost <= lower1 && best_cost <= lower2) break;

        if (lower1 == lower2 && !leaf1) {
            // Both children swallow the box, so area cannot choose: take the nearer centre.
            lower1 = 0.0;
            lower2 = 0.0;
            for (u32 i = 0; i < 3; ++i) {
                const f64 centre_d = centre_m(box_m, i);
                const f64 d1 = centre_m(n1.box_m, i) - centre_d;
                const f64 d2 = centre_m(n2.box_m, i) - centre_d;
                lower1 += d1 * d1;
                lower2 += d2 * d2;
            }
        }

        // Only an internal child can be entered, whatever the tie-break said.
        if (leaf2 || (lower1 < lower2 && !leaf1)) {
            index = child1;
            area_base = area1;
            direct_cost = direct1;
        } else {
            index = child2;
            area_base = area2;
            direct_cost = direct2;
        }
    }
    return best;
}

// Exchanges `down` (a child of A) with `up` (a child of A's other child S). Only links change, so
// every leaf keeps its slot and therefore its proxy ID.
void Bvh::swap_up(u32 down, u32 up) noexcept {
    const u32 a = nodes_[down].parent;
    const u32 s = nodes_[up].parent;
    HX_ASSERT(nodes_[s].parent == a && s != down);
    replace_child(a, down, up);
    replace_child(s, up, down);
    nodes_[up].parent = a;
    nodes_[down].parent = s;
    refit(s);
}

// With A = (B, C(F, G)), moves B or the sibling grandchildren so the smaller of the two inner
// surface areas wins, if any swap shrinks it. The caller refits A.
void Bvh::rotate(u32 a) noexcept {
    const Node& node_a = nodes_[a];
    HX_ASSERT(!is_leaf(node_a));
    const u32 b = node_a.child1;
    const u32 c = node_a.child2;
    const Node& node_b = nodes_[b];
    const Node& node_c = nodes_[c];
    const bool leaf_b = is_leaf(node_b);
    const bool leaf_c = is_leaf(node_c);
    if (leaf_b && leaf_c) return;

    u32 best_down = null_node;
    u32 best_up = null_node;
    f64 best_delta = 0.0;

    if (!leaf_c) {
        const u32 f = node_c.child1;
        const u32 g = node_c.child2;
        const f64 area_c = half_area_m2(node_c.box_m);
        const f64 delta_bf = half_area_m2(merged(node_b.box_m, nodes_[g].box_m)) - area_c;
        if (delta_bf < best_delta) {
            best_down = b;
            best_up = f;
            best_delta = delta_bf;
        }
        const f64 delta_bg = half_area_m2(merged(node_b.box_m, nodes_[f].box_m)) - area_c;
        if (delta_bg < best_delta) {
            best_down = b;
            best_up = g;
            best_delta = delta_bg;
        }
    }
    if (!leaf_b) {
        const u32 d = node_b.child1;
        const u32 e = node_b.child2;
        const f64 area_b = half_area_m2(node_b.box_m);
        const f64 delta_cd = half_area_m2(merged(node_c.box_m, nodes_[e].box_m)) - area_b;
        if (delta_cd < best_delta) {
            best_down = c;
            best_up = d;
            best_delta = delta_cd;
        }
        const f64 delta_ce = half_area_m2(merged(node_c.box_m, nodes_[d].box_m)) - area_b;
        if (delta_ce < best_delta) {
            best_down = c;
            best_up = e;
            best_delta = delta_ce;
        }
    }
    if (best_down != null_node) swap_up(best_down, best_up);
}

void Bvh::insert_leaf(u32 leaf) {
    if (root_ == null_node) {
        root_ = leaf;
        nodes_[leaf].parent = null_node;
        return;
    }
    const u32 sibling = find_best_sibling(nodes_[leaf].box_m);
    const u32 old_parent = nodes_[sibling].parent;
    const u32 parent = allocate_node();
    nodes_[parent].parent = old_parent;
    nodes_[parent].child1 = sibling;
    nodes_[parent].child2 = leaf;
    nodes_[sibling].parent = parent;
    nodes_[leaf].parent = parent;
    if (old_parent == null_node) {
        root_ = parent;
    } else {
        replace_child(old_parent, sibling, parent);
    }
    for (u32 index = parent; index != null_node; index = nodes_[index].parent) {
        refit(index);
        rotate(index);
        refit(index);
    }
}

void Bvh::remove_leaf(u32 leaf) {
    if (leaf == root_) {
        root_ = null_node;
        return;
    }
    const u32 parent = nodes_[leaf].parent;
    const u32 grand = nodes_[parent].parent;
    const u32 sibling = nodes_[parent].child1 == leaf ? nodes_[parent].child2 : nodes_[parent].child1;
    nodes_[sibling].parent = grand;
    if (grand == null_node) {
        root_ = sibling;
    } else {
        replace_child(grand, parent, sibling);
    }
    free_node(parent);
    for (u32 index = grand; index != null_node; index = nodes_[index].parent) refit(index);
}

ProxyId Bvh::insert(const Aabb& bounds_m, u64 user_data) {
    // By value first: the argument may refer into nodes_, which allocation can reallocate.
    HX_CHECK(is_valid_box(bounds_m));
    const Aabb fat_m = grown(bounds_m, config_.margin_m);
    const u32 leaf = allocate_node();
    nodes_[leaf].box_m = fat_m;
    nodes_[leaf].user_data = user_data;
    ++proxy_count_;
    insert_leaf(leaf);
    return leaf;
}

void Bvh::remove(ProxyId proxy) {
    HX_CHECK(is_proxy(proxy));
    remove_leaf(proxy);
    free_node(proxy);
    --proxy_count_;
}

bool Bvh::move(ProxyId proxy, const Aabb& requested_m, Vec3 displacement_m) {
    const Aabb bounds_m = requested_m;
    HX_CHECK(is_proxy(proxy));
    HX_CHECK(is_valid_box(bounds_m));
    HX_CHECK(is_finite(displacement_m));
    const Aabb& stored_m = nodes_[proxy].box_m;
    if (encloses(stored_m, bounds_m) &&
        encloses(grown(bounds_m, 4.0f * config_.margin_m), stored_m)) {
        return false;
    }
    const Vec3 stretch_m{displacement_m.x * config_.displacement_multiplier,
                         displacement_m.y * config_.displacement_multiplier,
                         displacement_m.z * config_.displacement_multiplier};
    const Aabb fat_m = grown(bounds_m, config_.margin_m, stretch_m);
    remove_leaf(proxy);
    nodes_[proxy].box_m = fat_m;
    insert_leaf(proxy);
    return true;
}

bool Bvh::is_proxy(ProxyId proxy) const noexcept {
    return proxy < nodes_.size() && nodes_[proxy].height == 0 && is_leaf(nodes_[proxy]);
}

const Aabb& Bvh::fat_bounds(ProxyId proxy) const noexcept {
    HX_CHECK(is_proxy(proxy));
    return nodes_[proxy].box_m;
}

u64 Bvh::user_data(ProxyId proxy) const noexcept {
    HX_CHECK(is_proxy(proxy));
    return nodes_[proxy].user_data;
}

Aabb Bvh::root_bounds() const noexcept {
    constexpr f32 inf = std::numeric_limits<f32>::infinity();
    if (root_ == null_node) return {{inf, inf, inf}, {-inf, -inf, -inf}};
    return nodes_[root_].box_m;
}

u32 Bvh::build_range(u32* items, u32* scratch, u32 count, u32 depth) {
    HX_ASSERT(count >= 1);
    if (count == 1) return items[0];

    std::array<f64, 3> low_m{};
    std::array<f64, 3> high_m{};
    for (u32 a = 0; a < 3; ++a) {
        low_m[a] = high_m[a] = centre_m(nodes_[items[0]].box_m, a);
        for (u32 i = 1; i < count; ++i) {
            const f64 c = centre_m(nodes_[items[i]].box_m, a);
            low_m[a] = std::min(low_m[a], c);
            high_m[a] = std::max(high_m[a], c);
        }
    }
    u32 split_axis = 0;
    for (u32 a = 1; a < 3; ++a) {
        if (high_m[a] - low_m[a] > high_m[split_axis] - low_m[split_axis]) split_axis = a;
    }
    const f64 axis_low_m = low_m[split_axis];
    const f64 axis_extent_m = high_m[split_axis] - low_m[split_axis];

    u32 left_count = count / 2;
    bool partitioned = false;
    if (count > 2 && axis_extent_m > 0.0 && depth < sah_depth_limit) {
        // Dividing the offset by the extent keeps the ratio in [0, 1] for any positive extent; a
        // reciprocal scale overflows for extents near the subnormal range.
        const auto bin_of = [&](u32 item) {
            const f64 t = (centre_m(nodes_[item].box_m, split_axis) - axis_low_m) / axis_extent_m;
            const f64 scaled = std::clamp(t * static_cast<f64>(bin_count), 0.0,
                                          static_cast<f64>(bin_count - 1));
            return static_cast<u32>(scaled);
        };
        std::array<Aabb, bin_count> bin_box{};
        std::array<u32, bin_count> bin_items{};
        constexpr f32 inf = std::numeric_limits<f32>::infinity();
        bin_box.fill(Aabb{{inf, inf, inf}, {-inf, -inf, -inf}});
        for (u32 i = 0; i < count; ++i) {
            const u32 bin = bin_of(items[i]);
            ++bin_items[bin];
            bin_box[bin] = merged(bin_box[bin], nodes_[items[i]].box_m);
        }
        std::array<f64, bin_count - 1> right_cost{};
        Aabb sweep_m = bin_box[bin_count - 1];
        u32 sweep_items = bin_items[bin_count - 1];
        for (u32 split = bin_count - 1; split-- > 0;) {
            // An empty sweep has an inverted box, whose area times zero would be NaN.
            right_cost[split] = sweep_items == 0 ? 0.0 : half_area_m2(sweep_m) * static_cast<f64>(sweep_items);
            sweep_m = merged(sweep_m, bin_box[split]);
            sweep_items += bin_items[split];
        }
        sweep_m = bin_box[0];
        sweep_items = bin_items[0];
        f64 best_cost = std::numeric_limits<f64>::max();
        u32 best_split = bin_count;
        u32 best_left = 0;
        for (u32 split = 0; split < bin_count - 1; ++split) {
            if (sweep_items > 0 && sweep_items < count) {
                const f64 cost = half_area_m2(sweep_m) * static_cast<f64>(sweep_items) +
                                 right_cost[split];
                if (cost < best_cost) {
                    best_cost = cost;
                    best_split = split;
                    best_left = sweep_items;
                }
            }
            sweep_m = merged(sweep_m, bin_box[split + 1]);
            sweep_items += bin_items[split + 1];
        }
        if (best_split < bin_count) {
            // The sweep gives both write offsets. Preserve input index order on both
            // sides, including coincident subtrees that split without another comparison.
            u32 left = 0;
            u32 right = best_left;
            for (u32 i = 0; i < count; ++i) {
                const u32 item = items[i];
                scratch[bin_of(item) <= best_split ? left++ : right++] = item;
            }
            HX_ASSERT(left == best_left && right == count && left > 0 && left < count);
            left_count = best_left;
            std::swap(items, scratch);
            partitioned = true;
        }
    }
    if (!partitioned && count > 2 && axis_extent_m > 0.0) {
        // At the depth limit even the order within each half matters for later ties.
        std::sort(items, items + count, [&](u32 a, u32 b) {
            const f64 ca = centre_m(nodes_[a].box_m, split_axis);
            const f64 cb = centre_m(nodes_[b].box_m, split_axis);
            return ca == cb ? a < b : ca < cb;
        });
    }

    const u32 left = build_range(items, scratch, left_count, depth + 1);
    const u32 right = build_range(items + left_count, scratch + left_count, count - left_count, depth + 1);
    const u32 node = allocate_node();
    nodes_[node].child1 = left;
    nodes_[node].child2 = right;
    nodes_[left].parent = node;
    nodes_[right].parent = node;
    refit(node);
    return node;
}

void Bvh::build(std::span<const Aabb> bounds_m, std::span<const u64> user_data) {
    HX_CHECK(user_data.empty() || user_data.size() == bounds_m.size());
    HX_CHECK(bounds_m.size() < 0x7fffffffu / 2);
    // Clearing and reserving rewrite the node array, so inputs that live inside it are copied out.
    const auto inside_nodes = [&](const void* first, usize bytes) {
        const auto begin = reinterpret_cast<std::uintptr_t>(first);
        const auto nodes_begin = reinterpret_cast<std::uintptr_t>(nodes_.data());
        return begin < nodes_begin + nodes_.capacity() * sizeof(Node) &&
               nodes_begin < begin + bytes;
    };
    std::vector<Aabb> bounds_copy;
    std::vector<u64> user_copy;
    if (inside_nodes(bounds_m.data(), bounds_m.size_bytes())) {
        bounds_copy.assign(bounds_m.begin(), bounds_m.end());
        bounds_m = bounds_copy;
    }
    if (inside_nodes(user_data.data(), user_data.size_bytes())) {
        user_copy.assign(user_data.begin(), user_data.end());
        user_data = user_copy;
    }
    clear();
    if (bounds_m.empty()) return;
    const u32 count = static_cast<u32>(bounds_m.size());
    nodes_.reserve(static_cast<usize>(count) * 2 - 1);
    for (u32 i = 0; i < count; ++i) {
        HX_CHECK(is_valid_box(bounds_m[i]));
        const u32 leaf = allocate_node();
        nodes_[leaf].box_m = grown(bounds_m[i], config_.margin_m);
        nodes_[leaf].user_data = user_data.empty() ? i : user_data[i];
    }
    proxy_count_ = count;
    // Alternate the two halves at each split to avoid per-node allocations and copies back.
    std::vector<u32> items(static_cast<usize>(count) * 2);
    for (u32 i = 0; i < count; ++i) items[i] = i;
    root_ = build_range(items.data(), items.data() + count, count, 0);
    nodes_[root_].parent = null_node;
}

BvhStats Bvh::stats() const noexcept {
    BvhStats result{proxy_count_, live_node_count_, 0, 0.0, 0.0};
    if (root_ == null_node) return result;
    result.height = static_cast<u32>(nodes_[root_].height);
    for (const Node& node : nodes_) {
        if (node.height > 0) result.sah_cost_m2 += 2.0 * half_area_m2(node.box_m);
    }
    const f64 root_area_m2 = 2.0 * half_area_m2(nodes_[root_].box_m);
    if (root_area_m2 > 0.0) result.sah_cost_ratio = result.sah_cost_m2 / root_area_m2;
    return result;
}

bool Bvh::validate() const noexcept {
    u32 reached = 0;
    u32 leaves = 0;
    if (root_ != null_node) {
        if (root_ >= nodes_.size() || nodes_[root_].parent != null_node) return false;
        std::vector<u32> pending{root_};
        while (!pending.empty()) {
            const u32 index = pending.back();
            pending.pop_back();
            if (++reached > nodes_.size()) return false;
            const Node& node = nodes_[index];
            if (node.height < 0 || !is_valid_box(node.box_m)) return false;
            if (is_leaf(node)) {
                if (node.child2 != null_node || node.height != 0) return false;
                ++leaves;
                continue;
            }
            if (node.child1 >= nodes_.size() || node.child2 >= nodes_.size() ||
                node.child1 == node.child2) {
                return false;
            }
            const Node& a = nodes_[node.child1];
            const Node& b = nodes_[node.child2];
            if (a.parent != index || b.parent != index) return false;
            if (node.height != 1 + std::max(a.height, b.height)) return false;
            if (node.box_m.min_m != min(a.box_m.min_m, b.box_m.min_m) ||
                node.box_m.max_m != max(a.box_m.max_m, b.box_m.max_m)) {
                return false;
            }
            pending.push_back(node.child1);
            pending.push_back(node.child2);
        }
    }
    if (leaves != proxy_count_ || reached != live_node_count_) return false;
    u32 free_count = 0;
    for (u32 index = free_head_; index != null_node; index = nodes_[index].parent) {
        if (index >= nodes_.size() || nodes_[index].height != -1 || ++free_count > nodes_.size()) {
            return false;
        }
    }
    return reached + free_count == nodes_.size();
}

f64 Bvh::conservative_ray_entry_m(const RaySetup& ray, const Aabb& box_m,
                                  f64 max_distance_m) noexcept {
    constexpr f64 inf = std::numeric_limits<f64>::infinity();
    f64 enter_m = 0.0;
    f64 exit_m = inf;
    const f64 low[3] = {static_cast<f64>(box_m.min_m.x), static_cast<f64>(box_m.min_m.y),
                           static_cast<f64>(box_m.min_m.z)};
    const f64 high[3] = {static_cast<f64>(box_m.max_m.x), static_cast<f64>(box_m.max_m.y),
                            static_cast<f64>(box_m.max_m.z)};
    for (int i = 0; i < 3; ++i) {
        if (ray.direction[i] == 0.0) {
            if (ray.origin_m[i] < low[i] || ray.origin_m[i] > high[i]) return -1.0;
            continue;
        }
        // Every f32 reciprocal fits in f64, and a box offset below 7e38 times it stays far below
        // the f64 limit, so no term is infinite or NaN, even for a subnormal direction.
        const f64 t1 = (low[i] - ray.origin_m[i]) * ray.inverse_direction[i];
        const f64 t2 = (high[i] - ray.origin_m[i]) * ray.inverse_direction[i];
        enter_m = std::max(enter_m, std::min(t1, t2));
        exit_m = std::min(exit_m, std::max(t1, t2));
    }
    // 1e-9 relative is far above the few ulp (1e-16) of error in the roundings above.
    constexpr f64 slack = 1.0e-9;
    const f64 allowance_m = slack * (std::fabs(enter_m) + std::fabs(exit_m)) + 1.0e-300;
    if (enter_m > exit_m + allowance_m) return -1.0;
    if (enter_m > max_distance_m + slack * max_distance_m + 1.0e-300) return -1.0;
    return enter_m;
}

}
