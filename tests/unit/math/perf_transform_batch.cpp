#include "batch.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/skinning_batch.hpp"
#include "cogitar/math/transform_batch.hpp"
#include "perf_macos_qos.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ratio>
#include <vector>

namespace {

using namespace hx;
using namespace hx::math;
using detail::BatchKernels;

template <class Kernel, class Read>
f64 measure(usize count, Kernel run, Read read, f64& checksum) {
    std::array<f64, 7> samples{};
    const usize passes = (1u << 20) / count;
    run();
    for (f64& sample : samples) {
        const auto start = std::chrono::steady_clock::now();
        for (usize i = 0; i < passes; ++i)
            run();
        const auto elapsed = std::chrono::steady_clock::now() - start;
        sample = std::chrono::duration<f64, std::nano>(elapsed).count() /
                 static_cast<f64>(passes * count);
        checksum += static_cast<f64>(read());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

}

int main() {
    perf_request_macos_interactive_qos();
    const BatchKernels& scalar = *detail::batch_kernels(cpu::KernelTier::scalar);
    const BatchKernels& best = detail::batch_dispatch();
    const Mat3x4 matrix{{{1, 2, 3}, {2, -1, 4}, {0, 3, -2}, {5, -7, 9}}};
    const float values[]{1, 2, 3, 2, -1, 4, 0, 3, -2, 5, -7, 9};
    std::array<Mat3x4, 128> palette{};
    std::array<DualQuat, palette.size()> dual_palette{};
    for (usize j = 0; j < palette.size(); ++j) {
        const f32 index = static_cast<f32>(j);
        const Quat rotation = quat_from_axis_angle({0.6f, 0.8f, 0}, index * 0.049f);
        const Vec3 translation_m{index * 0.05f, -7, 9};
        palette[j] = mat3x4_from_trs(translation_m, rotation, {1, 1, 1});
        dual_palette[j] = dual_quat_from_rigid(rotation, translation_m);
    }
    f64 checksum = 0;
    constexpr const char* labels[]{"scalar", "sse4.2", "avx2", "avx512", "neon"};
    std::printf("Scalar / %s (ns per point, pair or vertex; kernel only)\n",
                labels[static_cast<usize>(best.tier)]);
    for (const usize count : {64u, 1024u, 8192u, 65536u}) {
        std::vector<f32> x(count), y(count), z(count), ox(count), oy(count), oz(count);
        std::vector<Vec3> in(count), out(count);
        std::vector<Mat3x4> parents(count, matrix), affine_out(count);
        std::vector<Mat4x4> full(count, extend(matrix)), full_out(count);
        std::vector<SkinDirections> dirs(count, {{0, 1, 0}, {1, 0, 0}}), dirs_out(count);
        std::vector<SkinInfluences> skin(count);
        for (usize i = 0; i < count; ++i) {
            x[i] = static_cast<f32>(i % 19);
            y[i] = static_cast<f32>(i % 29);
            z[i] = static_cast<f32>(i % 13);
            in[i] = {x[i], y[i], z[i]};
            for (usize j = 0; j < 4; ++j) {
                skin[i].joints[j] = static_cast<u16>((i * 79 + j * 17) % palette.size());
                skin[i].weights[j] = 0.25f;
            }
        }
        const f32* sources[]{x.data(), y.data(), z.data()};
        f32* targets[]{ox.data(), oy.data(), oz.data()};
        const auto row = [&](const char* name, auto run, auto read) {
            const f64 a = measure(count, [&] { run(scalar); }, read, checksum);
            const f64 b = measure(count, [&] { run(best); }, read, checksum);
            std::printf("%5zu %-16s %7.3f / %7.3f\n", count, name, a, b);
        };
        row(
            "points SoA",
            [&](const auto& k) { k.transform_soa(values, true, sources, targets, count); },
            [&] { return ox[count / 2]; });
        row(
            "points AoS",
            [&](const auto& k) { k.transform_aos(values, true, in.data(), out.data(), count); },
            [&] { return out[count / 2].x; });
        row(
            "compose affine",
            [&](const auto& k) {
                k.compose_affine(parents.data(), parents.data(), affine_out.data(), count);
            },
            [&] { return affine_out[count / 2].columns[3].x; });
        row(
            "compose full",
            [&](const auto& k) {
                k.compose_full(full.data(), full.data(), full_out.data(), count);
            },
            [&] { return full_out[count / 2].columns[3].x; });
        for (const bool dqs : {false, true}) {
            for (const bool frame : {false, true}) {
                row(
                    dqs ? (frame ? "DQS PNT" : "DQS P") : (frame ? "LBS PNT" : "LBS P"),
                    [&](const auto& k) {
                        const auto kernel = dqs ? k.skin_dqs : k.skin;
                        const void* joints = dqs ? static_cast<const void*>(dual_palette.data())
                                                 : static_cast<const void*>(palette.data());
                        kernel(joints, skin.data(), in.data(), out.data(),
                               frame ? dirs.data() : nullptr, frame ? dirs_out.data() : nullptr,
                               count);
                    },
                    [&] { return out[count / 2].x + (frame ? dirs_out[count / 2].normal.x : 0.0f); });
            }
        }
    }
    std::printf("checksum %.3f\n", checksum);
}
