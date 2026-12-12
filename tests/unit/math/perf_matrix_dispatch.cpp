#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/vec.hpp"
#include "perf_matrix_dispatch_rows.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <ratio>

#if defined(HX_PLATFORM_MACOS)
#include <pthread.h>
#endif

namespace {

using namespace hx;
using namespace hx::test;

MatrixBlock sample(MathRandom& random) {
    MatrixBlock matrices{};
    const auto value = [&] { return static_cast<f32>(random.next_u32() >> 8) * 0x1p-23f - 1.0f; };
    for (math::Mat4x4& matrix : matrices) {
        for (math::Vec4& col : matrix.columns) {
            col = {value(), value(), value(), value()};
        }
    }
    return matrices;
}

}

int main() {
#if defined(HX_PLATFORM_MACOS)
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) != 0) {
        std::fputs("warning: unable to set user-interactive QoS\n", stderr);
    }
#endif

    using Clock = std::chrono::steady_clock;
    constexpr std::array<MatrixBlockKernel, 3> kernels{matrix_block_scalar, matrix_block_simulation,
                                                       matrix_block_fast};
    constexpr std::array names{"operator*", "simulation", "fast"};
    constexpr usize samples = 9;
    constexpr usize blocks_per_sample = 16'384;
    std::array<std::array<f64, samples>, kernels.size()> ns{};
    MathRandom random(0x8bcb0a6du);
    const MatrixBlock a = sample(random);
    const MatrixBlock b = sample(random);
    MatrixBlock out{};

    f64 checksum = 0;
    for (usize round = 0; round < samples; ++round) {
        for (usize position = 0; position < kernels.size(); ++position) {
            const usize op = (round + position) % kernels.size();
            const MatrixBlockKernel kernel = kernels[op];
            kernel(out, a, b);
            // The separate block entry points keep repeated stores observable without a barrier
            // per product and still let the compiler inline operator* into the consumer loop.
            const auto start = Clock::now();
            for (usize i = 0; i < blocks_per_sample; ++i) {
                kernel(out, a, b);
            }
            const auto elapsed = std::chrono::duration<f64, std::nano>(Clock::now() - start);
            ns[op][round] = elapsed.count() / static_cast<f64>(blocks_per_sample * a.size());
            for (const math::Mat4x4& m : out) {
                for (const math::Vec4& col : m.columns) {
                    checksum += static_cast<f64>(col.x) + static_cast<f64>(col.y) +
                                static_cast<f64>(col.z) + static_cast<f64>(col.w);
                }
            }
        }
    }
    for (usize op = 0; op < kernels.size(); ++op) {
        std::sort(ns[op].begin(), ns[op].end());
        std::printf("%s: median %.3f ns/matrix (min %.3f; max %.3f; %zu samples)\n", names[op],
                    ns[op][samples / 2], ns[op].front(), ns[op].back(), samples);
    }
    std::printf("checksum %.9f\n", checksum);
}
