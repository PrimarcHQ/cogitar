#include "base/cpu/tier.hpp"
#include "fast_f32_cases.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <thread>

namespace {

using namespace hx;
namespace cases = hx::test::fast_f32;

constexpr usize block_size = 4096;
constexpr usize worker_count = 6;
constexpr u32 sign_bit = 0x80000000;
constexpr u32 inf_word = 0x7f800000;
constexpr u32 normal_word_min = 0x00800000;

constexpr u32 bits(f32 x) { return std::bit_cast<u32>(x); }

u32 distance(f32 actual, f32 expected) {
    const u32 a = bits(actual), b = bits(expected);
    if ((a & ~sign_bit) >= inf_word || (b & ~sign_bit) >= inf_word) {
        return std::numeric_limits<u32>::max();
    }
    const u32 a_ordered = a & sign_bit ? ~a : a | sign_bit;
    const u32 b_ordered = b & sign_bit ? ~b : b | sign_bit;
    return std::max(a_ordered, b_ordered) - std::min(a_ordered, b_ordered);
}

struct Domain {
    u32 first, last;
    bool both_signs;

    u64 size() const { return (u64{last} - first + 1) * (both_signs ? 2 : 1); }
    f32 at(u64 index) const {
        const u64 magnitudes = u64{last} - first + 1;
        const bool negative = index >= magnitudes;
        const u32 magnitude = first + static_cast<u32>(negative ? index - magnitudes : index);
        return std::bit_cast<f32>(magnitude | (negative ? sign_bit : 0));
    }
};

struct Worst {
    u64 index = std::numeric_limits<u64>::max();
    u32 ulp = 0;
    u64 scalar_mismatches = 0;

    void record(u32 error, u64 at) {
        if (error > ulp || (error == ulp && at < index)) {
            index = at;
            ulp = error;
        }
    }
};

template <class Evaluate>
Worst sweep(Domain domain, std::span<const f32> slices, u64 sample_limit, const Evaluate& evaluate) {
    const u64 full_slice = domain.size();
    const u64 stride = sample_limit == 0 || full_slice * slices.size() <= sample_limit
                           ? 1
                           : std::max<u64>(1, (full_slice * slices.size()) / sample_limit);
    const u64 slice_size = (full_slice + stride - 1) / stride;
    const u64 blocks_per_slice = (slice_size + block_size - 1) / block_size;
    const u64 blocks = blocks_per_slice * slices.size();
    std::array<Worst, worker_count> results{};
    std::array<std::jthread, worker_count> workers;
    for (usize worker = 0; worker < workers.size(); ++worker) {
        workers[worker] = std::jthread([&, worker] {
            std::array<f32, block_size> in, rhs, out;
            usize previous_slice = slices.size();
            Worst worst;
            for (u64 block = worker; block < blocks; block += worker_count) {
                const auto slice = static_cast<usize>(block / blocks_per_slice);
                const u64 offset = (block % blocks_per_slice) * block_size;
                const usize count = static_cast<usize>(std::min<u64>(block_size, slice_size - offset));
                if (slice != previous_slice) {
                    rhs.fill(slices[slice]);
                    previous_slice = slice;
                }
                for (usize lane = 0; lane < count; ++lane) {
                    const u64 raw = std::min<u64>((offset + lane) * stride, full_slice - 1);
                    in[lane] = domain.at(raw);
                }
                // Padding sends domain endpoints through SIMD even on a partial final block.
                std::fill(in.begin() + static_cast<std::ptrdiff_t>(count), in.end(), in[count - 1]);
                evaluate(cases::Input(in), cases::Input(rhs), cases::Output(out),
                         count, slice * full_slice + offset * stride, stride, full_slice, worst);
            }
            results[worker] = worst;
        });
    }
    for (auto& worker : workers) worker.join();
    Worst worst;
    for (const auto result : results) {
        worst.record(result.ulp, result.index);
        worst.scalar_mismatches += result.scalar_mismatches;
    }
    return worst;
}

Domain unary_domain(const cases::Unary& fn) {
    const std::string_view name(fn.name);
    if (name == "atan") return {0, inf_word - 1, true};
    if (name == "log") return {normal_word_min, inf_word - 1, false};
    return {0, bits(fn.high), true};
}

constexpr auto pow_exponents() {
    std::array<f32, 33> values{};
    for (usize i = 0; i < values.size(); ++i) values[i] = static_cast<f32>(i) * 0.125f - 2;
    return values;
}

constexpr auto atan2_abscissas() {
    constexpr std::array positive{0x1p-126f, 0x1.6a09e6p-90f, 0x1.555556p-54f,
                                  0x1.8p-18f, 0x1p0f, 0x1.aaaaaap36f,
                                  0x1.4p82f, 0x1.fffffep127f};
    std::array<f32, 2 * positive.size()> values{};
    for (usize i = 0; i < positive.size(); ++i) {
        values[2 * i] = positive[i];
        values[2 * i + 1] = -positive[i];
    }
    return values;
}

const char* tier_label(cpu::KernelTier tier) {
    using enum cpu::KernelTier;
    switch (tier) {
    case scalar: return "scalar";
    case sse4_2: return "sse42";
    case avx2: return "avx2";
    case avx512: return "avx512";
    case neon: return "neon";
    }
    return "unknown";
}

}

int main(int argc, char** argv) {
    const u64 sample_limit = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 0;
    const auto tier = math::fast::batch_kernel_tier();
    if (const char* forced = std::getenv("COGITAR_FORCE_TIER")) {
        if (cpu::parse_kernel_tier_name(forced) != tier) {
            std::fprintf(stderr, "Requested %s, selected %s\n", forced, tier_label(tier));
            return EXIT_FAILURE;
        }
    }
    std::puts("function tier tested max_ulp arg1 arg2 (arguments in API order)");
    bool passed = true;
    for (const auto& fn : cases::unary) {
        const Domain domain = unary_domain(fn);
        const u64 stride = sample_limit == 0 || domain.size() <= sample_limit
                               ? 1
                               : std::max<u64>(1, domain.size() / sample_limit);
        const u64 tested = (domain.size() + stride - 1) / stride;
        const auto worst = sweep(domain, std::array{0.0f}, sample_limit,
            [&](auto in, auto, auto out, usize count, u64 base, u64 step, u64 full, Worst& result) {
                fn.fast_batch(in, out);
                for (usize i = 0; i < count; ++i) {
                    if (tier == cpu::KernelTier::scalar) {
                        result.scalar_mismatches += bits(out[i]) != bits(fn.approximation(in[i]));
                    }
                    const u64 idx = std::min<u64>(base + i * step, full - 1);
                    result.record(distance(out[i], fn.oracle(in[i])), idx);
                }
            });
        std::printf("%s %s %" PRIu64 " %" PRIu32 " %a -\n", fn.name, tier_label(tier),
                    tested, worst.ulp, static_cast<f64>(domain.at(worst.index)));
        if (worst.scalar_mismatches != 0) {
            std::fprintf(stderr, "%s: %" PRIu64 " scalar/span bit mismatches\n", fn.name,
                         worst.scalar_mismatches);
        }
        std::fflush(stdout);
        passed &= worst.ulp <= 4 && worst.scalar_mismatches == 0;
    }
    constexpr auto powers = pow_exponents();
    constexpr auto abscissas = atan2_abscissas();
    for (const auto& fn : cases::binary) {
        const bool pow = std::string_view(fn.name) == "pow";
        const Domain domain = pow ? Domain{bits(0.4f), bits(2.5f), false}
                                  : Domain{normal_word_min, inf_word - 1, true};
        const std::span<const f32> slices = pow ? std::span<const f32>(powers)
                                               : std::span<const f32>(abscissas);
        const u64 total = domain.size() * slices.size();
        const u64 stride = sample_limit == 0 || total <= sample_limit
                               ? 1
                               : std::max<u64>(1, total / sample_limit);
        const u64 tested = ((domain.size() + stride - 1) / stride) * slices.size();
        const auto worst = sweep(domain, slices, sample_limit,
            [&](auto in, auto rhs, auto out, usize count, u64 base, u64 step, u64 full, Worst& result) {
                fn.fast_batch(in, rhs, out);
                const u64 slice = base / full;
                const u64 slice_offset = base % full;
                for (usize i = 0; i < count; ++i) {
                    if (pow && tier == cpu::KernelTier::scalar) {
                        result.scalar_mismatches +=
                            bits(out[i]) != bits(fn.approximation(in[i], rhs[i]));
                    }
                    const u64 in_slice = std::min<u64>(slice_offset + i * step, full - 1);
                    result.record(distance(out[i], fn.oracle(in[i], rhs[i])), slice * full + in_slice);
                }
            });
        std::printf("%s %s %" PRIu64 " %" PRIu32 " %a %a\n", fn.name, tier_label(tier),
                    tested, worst.ulp,
                    static_cast<f64>(domain.at(worst.index % domain.size())),
                    static_cast<f64>(slices[worst.index / domain.size()]));
        if (worst.scalar_mismatches != 0) {
            std::fprintf(stderr, "%s: %" PRIu64 " scalar/span bit mismatches\n", fn.name,
                         worst.scalar_mismatches);
        }
        std::fflush(stdout);
        passed &= worst.ulp <= 4 && worst.scalar_mismatches == 0;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
