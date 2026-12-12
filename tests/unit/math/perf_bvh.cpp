#include "cogitar/math/bvh.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/projection.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace hx;
using namespace hx::math;

namespace {

constexpr u32 proxy_count = 100000;
constexpr u32 query_count = 20000;
constexpr usize round_count = 7;
using Clock = std::chrono::steady_clock;

f64 since_ns(Clock::time_point start) {
    return std::chrono::duration<f64, std::nano>(Clock::now() - start).count();
}

f64 median(std::array<f64, round_count> samples) {
    std::ranges::sort(samples);
    return samples[round_count / 2];
}

struct Scene {
    std::vector<Aabb> boxes;
    std::vector<Ray> rays;
    std::vector<Aabb> windows;
    std::vector<Vec3> steps;
};

Scene make_scene() {
    test::MathRandom random(0x51ab9u);
    const auto signed_unit = [&] { return random.next_f32_unit() * 2.0f - 1.0f; };
    const f32 half_size_m = 4.0f * std::cbrt(static_cast<f32>(proxy_count));
    Scene scene;
    for (u32 i = 0; i < proxy_count; ++i) {
        const Vec3 centre{signed_unit() * half_size_m, signed_unit() * half_size_m,
                          signed_unit() * half_size_m};
        const f32 extent_m = 0.1f + random.next_f32_unit() * 1.5f;
        scene.boxes.push_back({centre - Vec3{extent_m, extent_m, extent_m},
                               centre + Vec3{extent_m, extent_m, extent_m}});
        scene.steps.push_back(normalize(Vec3{signed_unit(), signed_unit(), signed_unit() + 2.0f}));
    }
    for (u32 i = 0; i < query_count; ++i) {
        const Vec3 origin{signed_unit() * half_size_m, signed_unit() * half_size_m,
                          signed_unit() * half_size_m};
        scene.rays.push_back(
            {origin, normalize(Vec3{signed_unit(), signed_unit(), signed_unit() + 0.01f})});
        // A 10 m window: the size of a typical contact or sensor query.
        scene.windows.push_back({origin - Vec3{5, 5, 5}, origin + Vec3{5, 5, 5}});
    }
    return scene;
}

}

int main() {
    const Scene scene = make_scene();
    BvhConfig config;
    Bvh tree(config);
    std::array<f64, round_count> build_ns{};
    std::array<f64, round_count> insert_ns{};
    for (usize round = 0; round < round_count; ++round) {
        auto start = Clock::now();
        tree.build(scene.boxes);
        build_ns[round] = since_ns(start);
        Bvh incremental(config);
        incremental.reserve_proxies(proxy_count);
        start = Clock::now();
        for (u32 i = 0; i < proxy_count; ++i) (void)incremental.insert(scene.boxes[i], i);
        insert_ns[round] = since_ns(start);
    }
    const BvhStats built = tree.stats();
    std::printf("build %u boxes: %.2f ms (median of %zu), height %u, SAH ratio %.1f\n", proxy_count,
                median(build_ns) * 1e-6, round_count, built.height, built.sah_cost_ratio);
    std::printf("insert %u boxes one by one: %.2f ms, %.0f ns/proxy\n", proxy_count,
                median(insert_ns) * 1e-6, median(insert_ns) / proxy_count);

    u64 checksum = 0;
    {
        std::vector<Aabb> boxes = scene.boxes;
        // 2 cm steps stay inside the 10 cm margin for several frames; 0.5 m steps always leave it.
        // One warm pass first, so the 2 cm figure is the steady state and not the first refit.
        for (const f32 step_m : {0.02f, 0.5f}) {
            std::array<f64, round_count> move_ns{};
            u32 reinserted = 0;
            for (usize pass = 0; pass <= round_count; ++pass) {
                reinserted = 0;
                const auto start = Clock::now();
                for (u32 i = 0; i < proxy_count; ++i) {
                    const Vec3 step = scene.steps[i] * step_m;
                    boxes[i] = {boxes[i].min_m + step, boxes[i].max_m + step};
                    reinserted += tree.move(i, boxes[i], step) ? 1u : 0u;
                }
                if (pass > 0) move_ns[pass - 1] = since_ns(start);
            }
            std::printf("move, %.2f m step: %.0f ns/proxy, %.1f%% reinserted\n", step_m,
                        median(move_ns) / proxy_count, 100.0 * reinserted / proxy_count);
            const BvhStats moved = tree.stats();
            std::printf("  height %u, SAH ratio %.1f\n", moved.height, moved.sah_cost_ratio);
        }
    }

    const auto frustum = Frustum::from_view_projection(
        perspective_reversed_z_infinite(pi_f32 / 2, 1.5f, 0.5f, ClipConvention::vulkan),
        ClipConvention::vulkan);
    if (!frustum) return 1;
    std::array<f64, round_count> overlap_ns{};
    std::array<f64, round_count> ray_ns{};
    std::array<f64, round_count> frustum_ns{};
    u64 overlap_hits = 0;
    u64 ray_hits = 0;
    u64 frustum_hits = 0;
    for (usize round = 0; round < round_count; ++round) {
        overlap_hits = ray_hits = frustum_hits = 0;
        auto start = Clock::now();
        for (const Aabb& window : scene.windows) {
            tree.query_overlap(window, [&](ProxyId id, u64) { ++overlap_hits; checksum += id; return true; });
        }
        overlap_ns[round] = since_ns(start);
        start = Clock::now();
        for (const Ray& ray : scene.rays) {
            // Closest-hit use: clip to every hit so traversal order matters.
            tree.query_ray(ray, 1000.0f, [&](ProxyId id, u64, f32 hit_m) {
                ++ray_hits;
                checksum += id;
                return hit_m;
            });
        }
        ray_ns[round] = since_ns(start);
        start = Clock::now();
        for (u32 q = 0; q < query_count / 20; ++q) {
            tree.query_frustum(*frustum, [&](ProxyId id, u64) { ++frustum_hits; checksum += id; return true; });
        }
        frustum_ns[round] = since_ns(start);
    }
    std::printf("AABB query (10 m window): %.0f ns/query, %.1f hits/query\n",
                median(overlap_ns) / query_count, static_cast<f64>(overlap_hits) / query_count);
    std::printf("ray query (closest hit): %.0f ns/query, %.2f hits/query\n",
                median(ray_ns) / query_count, static_cast<f64>(ray_hits) / query_count);
    std::printf("frustum query (whole scene): %.0f ns/query, %.0f hits/query\n",
                median(frustum_ns) / (query_count / 20), static_cast<f64>(frustum_hits) / (query_count / 20));
    std::printf("checksum %llu\n", static_cast<unsigned long long>(checksum));
}
