#include "batch.hpp"
#include "cogitar/math/projection.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

// Reports ns per object for each tier's culling kernels; it asserts nothing about time.
namespace {

using namespace hx;
using namespace hx::math;
using hx::math::detail::BatchKernels;

constexpr usize trials = 7;

const char* tier_name(cpu::KernelTier tier) {
    switch (tier) {
    case cpu::KernelTier::scalar:
        return "scalar";
    case cpu::KernelTier::sse4_2:
        return "sse4.2";
    case cpu::KernelTier::avx2:
        return "avx2";
    case cpu::KernelTier::avx512:
        return "avx512";
    case cpu::KernelTier::neon:
        return "neon";
    }
    return "?";
}

// The same mix as the tests: most spheres are small, a few are large enough to cross faces.
struct Scene {
    std::array<std::vector<f32>, 4> sphere;
    std::array<std::vector<f32>, 6> centre;
    std::array<std::vector<f32>, 6> min_max;
};

Scene make_scene(usize count) {
    test::MathRandom random(0xc0117u);
    const auto uniform = [&](f32 low, f32 high) { return low + (high - low) * random.next_f32_unit(); };
    Scene scene;
    for (auto& array : scene.sphere) array.reserve(count);
    for (auto& array : scene.centre) array.reserve(count);
    for (auto& array : scene.min_max) array.reserve(count);
    for (usize i = 0; i < count; ++i) {
        const f32 skew = random.next_f32_unit();
        const f32 size = 0.01f + 40.0f * skew * skew * skew;
        const Vec3 c{uniform(-300, 300), uniform(-300, 300), uniform(-300, 300)};
        const Vec3 e{size * random.next_f32_unit(), size * random.next_f32_unit(),
                     size * random.next_f32_unit()};
        const f32 sphere[]{c.x, c.y, c.z, size};
        const f32 centre[]{c.x, c.y, c.z, e.x, e.y, e.z};
        const f32 min_max[]{c.x - e.x, c.y - e.y, c.z - e.z, c.x + e.x, c.y + e.y, c.z + e.z};
        for (usize k = 0; k < 4; ++k) scene.sphere[k].push_back(sphere[k]);
        for (usize k = 0; k < 6; ++k) {
            scene.centre[k].push_back(centre[k]);
            scene.min_max[k].push_back(min_max[k]);
        }
    }
    return scene;
}

template <class Arrays>
std::vector<const f32*> pointers(const Arrays& arrays) {
    std::vector<const f32*> out;
    for (const auto& array : arrays) out.push_back(array.data());
    return out;
}

template <class Run>
f64 ns_per_object(Run run, usize count) {
    using Clock = std::chrono::steady_clock;
    // Enough passes that one trial lasts a few milliseconds even at 10k objects.
    const usize passes = std::max<usize>(1, 4'000'000 / count);
    std::array<f64, trials> samples{};
    for (auto& sample : samples) {
        const auto start = Clock::now();
        for (usize pass = 0; pass < passes; ++pass) run();
        sample = std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
                 static_cast<f64>(passes * count);
    }
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

struct Form {
    const char* name;
    CogitarCullRelations* BatchKernels::* relations;
    CogitarCullMask* BatchKernels::* mask;
    const std::array<std::vector<f32>, 4>* four;
    const std::array<std::vector<f32>, 6>* six;
};

}

int main() {
    const Mat4x4 view = look_at({2, 3, 4}, {-10, 1, -30}, {0, 1, 0});
    const auto frustum = Frustum::from_view_projection(
        perspective_reversed_z(1.0f, 1.6f, 0.1f, 300.0f) * view);
    if (!frustum) return 1;
    std::array<f32, 24> planes{};
    for (usize p = 0; p < 6; ++p) {
        const Plane& plane = frustum->planes()[p];
        planes[4 * p] = plane.normal.x;
        planes[4 * p + 1] = plane.normal.y;
        planes[4 * p + 2] = plane.normal.z;
        planes[4 * p + 3] = plane.distance_m;
    }
    constexpr std::array tiers{cpu::KernelTier::scalar, cpu::KernelTier::sse4_2,
                               cpu::KernelTier::avx2, cpu::KernelTier::avx512,
                               cpu::KernelTier::neon};
    std::printf("ns per object, median of %zu trials\n", trials);
    std::printf("%-10s %-7s %-8s %9s %9s\n", "bound", "tier", "objects", "relations", "mask");
    u64 checksum = 0;
    for (const usize count : {usize{10'000}, usize{1'000'000}}) {
        const Scene scene = make_scene(count);
        const std::array forms{
            Form{"sphere", &BatchKernels::cull_sphere_relations, &BatchKernels::cull_sphere_mask,
                 &scene.sphere, nullptr},
            Form{"min/max", &BatchKernels::cull_min_max_relations, &BatchKernels::cull_min_max_mask,
                 nullptr, &scene.min_max},
            Form{"ctr/ext", &BatchKernels::cull_centre_relations, &BatchKernels::cull_centre_mask,
                 nullptr, &scene.centre},
        };
        std::vector<u8> relations(count);
        std::vector<u64> mask((count + 63) / 64);
        for (const auto& form : forms) {
            const auto in = form.four != nullptr ? pointers(*form.four) : pointers(*form.six);
            for (const auto tier : tiers) {
                const BatchKernels* kernels = detail::batch_kernels(tier);
                if (kernels == nullptr) continue;
                const f64 relations_ns = ns_per_object(
                    [&] { (kernels->*form.relations)(planes.data(), in.data(), relations.data(), count); },
                    count);
                const f64 mask_ns = ns_per_object(
                    [&] { (kernels->*form.mask)(planes.data(), in.data(), mask.data(), count); }, count);
                checksum += relations[count / 2] + mask[count / 128];
                std::printf("%-10s %-7s %8zu %9.3f %9.3f\n", form.name, tier_name(tier), count,
                            relations_ns, mask_ns);
            }
        }
    }
    std::printf("(checksum %llu)\n", static_cast<unsigned long long>(checksum));
}
