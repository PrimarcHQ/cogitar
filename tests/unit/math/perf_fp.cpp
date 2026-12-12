#include "fp_dot.hpp"
#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "hx/test/test.hpp"

#if defined(HX_PLATFORM_MACOS)
#include "hx/os/thread.hpp"
#else
#endif

#include <nanobench.h>

#include <array>
#include <bit>
#include <print>
#include <vector>

namespace {

using namespace hx;
using namespace hx::test::fp;
using namespace ankerl::nanobench;

constexpr u64 epoch_count = 7;

void request_performance_core() {
#if defined(HX_PLATFORM_MACOS)
    HX_CHECK(os::set_thread_qos(os::ThreadQos::user_interactive).has_value());
    HX_CHECK(os::thread_qos() == os::ThreadQos::user_interactive);
#else
#endif
}

f64 median_ns(const Bench& bench) {
    HX_CHECK(bench.results().size() == 1);
    return bench.results().front().median(Result::Measure::elapsed) * 1e9;
}

TEST_CASE("ieee_check") {
    request_performance_core();
#if defined(HX_PLATFORM_MACOS)
    constexpr f64 limit_ns = 3.0;
#else
    constexpr f64 limit_ns = 6.0;
#endif
    constexpr u64 iterations_per_epoch = 1'000'000;
    Bench bench;
    bench.epochs(epoch_count).epochIterations(iterations_per_epoch).warmup(10'000);
    bench.run("IEEE environment", [] { doNotOptimizeAway(cpu::is_ieee_fp_environment()); });
    const f64 elapsed_ns = median_ns(bench);
    std::println("IEEE p50 {:.3f} ns/check (limit {:.3f}); {} epochs x {} checks", elapsed_ns,
                 limit_ns, epoch_count, iterations_per_epoch);
    CHECK(elapsed_ns <= limit_ns);
}

template <typename DotCall>
f64 time_dot(const char* name, DotCall dot) {
    constexpr u64 iterations_per_epoch = 16;
    Bench bench;
    bench.epochs(epoch_count).epochIterations(iterations_per_epoch).warmup(1);
    bench.run(name, [&] { doNotOptimizeAway(dot()); });
    return median_ns(bench);
}

bool can_run_fma() noexcept {
#if defined(HX_CPU_X86)
    const cpu::FeatureSet features = cpu::features();
    return features.has(cpu::Feature::avx) && features.has(cpu::Feature::fma);
#else
    return true;
#endif
}

TEST_CASE("dot_throughput_witness") {
    HX_REQUIRE(can_run_fma());
    std::array<f32, 2 * dot_left_terms> a{};
    std::array<f32, 2 * dot_right_terms> b{};
    for (usize lane = 0; lane < dot_left_terms; ++lane) {
        a[lane] = -1.0f;
        a[lane + dot_left_terms] = 0x1.0008p0f;
    }
    for (usize lane = 0; lane < dot_right_terms; ++lane) {
        b[lane] = 1.0f;
        b[lane + dot_right_terms] = 0x1.fffp-1f;
    }
    // Each fused scalar chain contributes exactly -2^-26, with an exact fixed reduction.
    constexpr auto fused_bits = std::bit_cast<u32>(-0x1p-26f * static_cast<f32>(dot_stream_count));
    CHECK(std::bit_cast<u32>(dot_throughput_unfused(a, b, 1)) == 0);
    CHECK(std::bit_cast<u32>(dot_throughput_contracted(a, b, 1)) == fused_bits);
    CHECK(std::bit_cast<u32>(dot_throughput_explicit_fma(a, b, 1)) == fused_bits);
}

TEST_CASE("dot_product") {
    request_performance_core();
    HX_REQUIRE(can_run_fma());
    constexpr usize count = 1'000'000;
    constexpr std::array witness_a{-1.0f, 0x1.0008p0f};
    constexpr std::array witness_b{1.0f, 0x1.fffp-1f};
    CHECK(std::bit_cast<u32>(dot_unfused(witness_a, witness_b)) == 0);
    CHECK(std::bit_cast<u32>(dot_contracted(witness_a, witness_b)) == 0xB2800000);
    CHECK(std::bit_cast<u32>(dot_explicit_fma(witness_a, witness_b)) == 0xB2800000);
    std::vector<f32> a(count);
    std::vector<f32> b(count);
    for (usize index = 0; index < count; ++index) {
        a[index] = 0x1.0008p0f + static_cast<f32>(index % 101) * 0x1p-20f;
        b[index] = 0x1.fffp-1f + static_cast<f32>(index % 127) * 0x1p-20f;
    }
    CHECK(std::bit_cast<u32>(dot_explicit_fma(a, b)) == std::bit_cast<u32>(dot_contracted(a, b)));
    const f64 chain_off_ns = time_dot("chain, contract off", [&] { return dot_unfused(a, b); });
    const f64 chain_on_ns = time_dot("chain, contract on", [&] { return dot_contracted(a, b); });
    const f64 chain_explicit_ns =
        time_dot("chain, explicit std::fma", [&] { return dot_explicit_fma(a, b); });
    std::println("Chain p50 off/on/explicit {:.0f}/{:.0f}/{:.0f} ns ({} terms; report only)",
                 chain_off_ns, chain_on_ns, chain_explicit_ns, count);
    constexpr usize blocks = 125;
    constexpr usize passes = count / (blocks * dot_stream_count);
    constexpr usize working_set_bytes = blocks * (dot_left_terms + dot_right_terms) * sizeof(f32);
    static_assert(passes * blocks * dot_stream_count == count);
    const DotInput left = DotInput(a).first(blocks * dot_left_terms);
    const DotInput right = DotInput(b).first(blocks * dot_right_terms);
    CHECK(std::bit_cast<u32>(dot_throughput_explicit_fma(left, right, passes)) ==
          std::bit_cast<u32>(dot_throughput_contracted(left, right, passes)));
    const f64 off_ns = time_dot("throughput, contract off",
                                [&] { return dot_throughput_unfused(left, right, passes); });
    const f64 on_ns = time_dot("throughput, contract on",
                               [&] { return dot_throughput_contracted(left, right, passes); });
    const f64 explicit_ns = time_dot("throughput, explicit FMA", [&] {
        return dot_throughput_explicit_fma(left, right, passes);
    });
    const f64 off_tax_pct = 100.0 * (off_ns / on_ns - 1.0);
    const f64 explicit_tax_pct = 100.0 * (explicit_ns / on_ns - 1.0);
    std::println("Throughput p50 off/on/explicit {:.0f}/{:.0f}/{:.0f} ns ({} terms); taxes "
                 "{:.2f}% (limit 10%) and {:.2f}% (limit 5%)",
                 off_ns, on_ns, explicit_ns, count, off_tax_pct, explicit_tax_pct);
    constexpr f64 fma_latency_cycles = 4.0;
    const f64 scale = fma_latency_cycles * static_cast<f64>(dot_stream_count) / chain_on_ns;
    std::println("Throughput cycles/iteration off/on/explicit {:.3f}/{:.3f}/{:.3f}; {} terms/iter, "
                 "{} B hot inputs, {} passes",
                 off_ns * scale, on_ns * scale, explicit_ns * scale, dot_stream_count,
                 working_set_bytes, passes);
    CHECK(off_tax_pct <= 10.0);
    CHECK(explicit_tax_pct <= 5.0);
}

}
