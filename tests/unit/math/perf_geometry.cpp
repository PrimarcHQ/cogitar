#include "cogitar/base/config.hpp"
#include "cogitar/math/conventions.hpp"
#include "cogitar/math/geometry.hpp"
#include "cogitar/math/projection.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ratio>

#include "perf_macos_qos.hpp"

namespace {

using namespace hx;
using namespace hx::math;

constexpr usize case_count = 1024;
constexpr usize block_count = 4096;
constexpr usize round_count = 9;

struct Case {
    Aabb box;
    Ray ray;
};

using Cases = std::array<Case, case_count>;
using Samples = std::array<f64, round_count>;

Cases make_cases() {
    test::MathRandom random(0x9ea42c7u);
    Cases cases{};
    for (Case& item : cases) {
        const Vec3 centre_m{(random.next_f32_unit() - 0.5f) * 48.0f,
                            (random.next_f32_unit() - 0.5f) * 32.0f,
                            random.next_f32_unit() * -48.0f};
        const f32 extent_m = 0.25f + random.next_f32_unit() * 4.0f;
        const Vec3 extent{extent_m, extent_m, extent_m};
        const Vec3 direction = normalize(Vec3{random.next_f32_unit() - 0.5f,
                                              random.next_f32_unit() - 0.5f, -1.0f});
        const Vec3 offset_m{(random.next_f32_unit() - 0.5f) * 16.0f, 0, 12};
        item = {Aabb{centre_m - extent, centre_m + extent}, Ray{centre_m + offset_m, direction}};
    }
    return cases;
}

template <class Work>
f64 measure(const Cases& cases, Work work, f64& checksum) {
    using Clock = std::chrono::steady_clock;
    f64 sum = 0.0;
    const auto start = Clock::now();
    for (usize block = 0; block < block_count; ++block) {
        for (const Case& item : cases) {
            sum += work(item);
        }
    }
    const auto elapsed = std::chrono::duration<f64, std::nano>(Clock::now() - start);
    checksum += sum;
    return elapsed.count() / static_cast<f64>(case_count * block_count);
}

void report(const char* name, Samples samples) {
    std::ranges::sort(samples);
    std::printf("%s: %.3f ns/test (min %.3f; max %.3f; %zu rounds)\n", name,
                samples[round_count / 2], samples.front(), samples.back(), round_count);
}

}

int main() {
    perf_request_macos_interactive_qos();
    const Cases cases = make_cases();
    const auto frustum =
        Frustum::from_view_projection(perspective_reversed_z_infinite(pi_f32 / 2, 1.5f, 0.5f));
    if (!frustum) return 1;
    const auto cull = [&](const Case& item) {
        return static_cast<f64>(classify(*frustum, item.box));
    };
    const auto cast = [](const Case& item) {
        return static_cast<f64>(ray_hit_distance_m(item.ray, item.box).value_or(-1.0f));
    };
    Samples cull_ns{};
    Samples cast_ns{};
    f64 cull_checksum = 0.0;
    f64 cast_checksum = 0.0;
    for (usize round = 0; round < round_count; ++round) {
        if (round % 2 == 0) {
            cull_ns[round] = measure(cases, cull, cull_checksum);
            cast_ns[round] = measure(cases, cast, cast_checksum);
        } else {
            cast_ns[round] = measure(cases, cast, cast_checksum);
            cull_ns[round] = measure(cases, cull, cull_checksum);
        }
    }
    report("frustum/AABB", cull_ns);
    report("ray/AABB", cast_ns);
    std::printf("checksums %.9f %.9f\n", cull_checksum, cast_checksum);
}
