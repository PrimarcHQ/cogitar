#include "batch.hpp"
#include "cogitar/base/types.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <vector>

namespace {

using namespace hx;
using hx::math::detail::BatchKernels;

constexpr usize count = 4096;
constexpr usize repeat = 200;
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

// Inputs stay in each function's usual domain, where the SIMD paths apply.
template <class Float>
std::vector<Float> inputs(f64 low, f64 high, u32 seed) {
    test::MathRandom random(seed);
    std::vector<Float> out(count);
    for (auto& value : out) {
        value = static_cast<Float>(low + (high - low) * static_cast<f64>(random.next_u32()) * 0x1p-32);
    }
    return out;
}

template <class Float, class Kernel>
f64 ns_per_element(Kernel kernel, const std::vector<Float>& in, f64& checksum) {
    using Clock = std::chrono::steady_clock;
    std::vector<Float> out(count);
    std::array<f64, trials> samples{};
    for (auto& sample : samples) {
        const auto start = Clock::now();
        for (usize pass = 0; pass < repeat; ++pass) kernel(in.data(), out.data(), count);
        sample = std::chrono::duration<f64, std::nano>(Clock::now() - start).count() /
                 static_cast<f64>(repeat * count);
        checksum += static_cast<f64>(out[count / 2]);
    }
    std::sort(samples.begin(), samples.end());
    return samples[trials / 2];
}

template <class Float, class Kernel>
f64 ns_per_pair(Kernel kernel, const std::vector<Float>& a, const std::vector<Float>& b, f64& checksum) {
    return ns_per_element<Float>(
        [&](const Float* in, Float* out, usize n) { kernel(in, b.data(), out, n); }, a, checksum);
}

struct PairRow {
    const char* name;
    CogitarBatch2F32* BatchKernels::* f32_kernel;
    CogitarBatch2F64* BatchKernels::* f64_kernel;
    f64 a_low, a_high, b_low, b_high;
};

struct Row {
    const char* name;
    CogitarBatchF32* BatchKernels::* f32_kernel;
    CogitarBatchF64* BatchKernels::* f64_kernel;
    f64 low, high;
};

}

int main() {
    constexpr std::array rows{
        Row{"sin", &BatchKernels::sin_f32, &BatchKernels::sin_f64, -10.0, 10.0},
        Row{"cos", &BatchKernels::cos_f32, &BatchKernels::cos_f64, -10.0, 10.0},
        Row{"tan", &BatchKernels::tan_f32, &BatchKernels::tan_f64, -1.5, 1.5},
        Row{"exp", &BatchKernels::exp_f32, &BatchKernels::exp_f64, -80.0, 80.0},
        Row{"log", &BatchKernels::log_f32, &BatchKernels::log_f64, 1e-3, 1e6},
        Row{"asin", &BatchKernels::asin_f32, &BatchKernels::asin_f64, -1.0, 1.0},
        Row{"acos", &BatchKernels::acos_f32, &BatchKernels::acos_f64, -1.0, 1.0},
        Row{"atan", &BatchKernels::atan_f32, &BatchKernels::atan_f64, -20.0, 20.0},
    };
    constexpr std::array pair_rows{
        PairRow{"atan2", &BatchKernels::atan2_f32, &BatchKernels::atan2_f64, -10.0, 10.0, -10.0, 10.0},
        PairRow{"pow", &BatchKernels::pow_f32, &BatchKernels::pow_f64, 1e-3, 1e3, -8.0, 8.0},
    };
    constexpr std::array tiers{cpu::KernelTier::scalar, cpu::KernelTier::sse4_2,
                               cpu::KernelTier::avx2, cpu::KernelTier::avx512,
                               cpu::KernelTier::neon};
    f64 checksum = 0;
    std::printf("ns per element on %zu-element arrays (median of %zu)\n", count, trials);
    std::printf("%-5s %-7s %8s %8s\n", "fn", "tier", "f32", "f64");
    for (const auto& row : rows) {
        const auto in32 = inputs<f32>(row.low, row.high, 0x5eed32u);
        const auto in64 = inputs<f64>(row.low, row.high, 0x5eed64u);
        for (const auto tier : tiers) {
            const auto* kernels = math::detail::batch_kernels(tier);
            if (kernels == nullptr) continue;
            const f64 t32 = ns_per_element<f32>(kernels->*row.f32_kernel, in32, checksum);
            const f64 t64 = ns_per_element<f64>(kernels->*row.f64_kernel, in64, checksum);
            std::printf("%-5s %-7s %8.2f %8.2f\n", row.name, tier_name(tier), t32, t64);
        }
    }
    for (const auto& row : pair_rows) {
        const auto a32 = inputs<f32>(row.a_low, row.a_high, 0xa32u), b32 = inputs<f32>(row.b_low, row.b_high, 0xb32u);
        const auto a64 = inputs<f64>(row.a_low, row.a_high, 0xa64u), b64 = inputs<f64>(row.b_low, row.b_high, 0xb64u);
        for (const auto tier : tiers) {
            const auto* kernels = math::detail::batch_kernels(tier);
            if (kernels == nullptr) continue;
            const f64 t32 = ns_per_pair<f32>(kernels->*row.f32_kernel, a32, b32, checksum);
            const f64 t64 = ns_per_pair<f64>(kernels->*row.f64_kernel, a64, b64, checksum);
            std::printf("%-5s %-7s %8.2f %8.2f\n", row.name, tier_name(tier), t32, t64);
        }
    }
    std::printf("(checksum %.6g)\n", checksum);
}
