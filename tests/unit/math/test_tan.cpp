#include "cogitar/base/cpu.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"
#include "tan_oracle_cases.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#ifndef COGITAR_NO_TEST_TIMINGS
#include <print>
#endif

namespace {

using namespace hx;
using namespace hx::math;
using namespace hx::test;

template <class Float, class Word, usize Count>
void check_tan_oracle(const std::array<TanOracleCase<Word>, Count>& cases) {
    for (const auto& entry : cases) {
        const auto input = std::bit_cast<Float>(entry.arg);
        const Word bits = std::bit_cast<Word>(math::tan(input));
        CAPTURE(input);
        CHECK(bits == entry.expected);
    }
}

TEST_CASE("binary32_tan_matches_mpfr_oracle") {
    check_tan_oracle<f32, u32>(tan_oracle_32);
}

TEST_CASE("binary64_tan_matches_mpfr_oracle") {
    check_tan_oracle<f64, u64>(tan_oracle_64);
}

template <class Float, class Word, usize Count>
u64 tan_replay(const std::array<TanOracleCase<Word>, Count>& cases) {
    u64 hash = 14695981039346656037ull;
    const auto add = [&hash](Word word) {
        const auto bits = std::bit_cast<Word>(math::tan(std::bit_cast<Float>(word)));
        hash = (hash ^ bits) * 1099511628211ull;
    };
    for (const auto& row : cases) {
        add(row.arg);
    }

    MathRandom random(0x7a11ceu);
    for (usize i = 0; i < 64 * 1024; ++i) {
        const auto high = static_cast<Word>(random.next_u32());
        if constexpr (sizeof(Word) == sizeof(u64)) {
            add((high << 32) | random.next_u32());
        } else {
            add(high);
        }
        const auto centered = static_cast<Float>(random.next_f32_unit()) * Float{8} - Float{4};
        add(std::bit_cast<Word>(centered));
    }
    return hash;
}

TEST_CASE("tan_matches_cross_platform_replay_digest") {
    const cpu::ScopedFpExceptionMask exceptions;
    const u64 hash32 = tan_replay<f32>(tan_oracle_32);
    const u64 hash64 = tan_replay<f64>(tan_oracle_64);
    std::printf("tan replay: f32 %016" PRIx64 ", f64 %016" PRIx64 "\n", hash32, hash64);
    CHECK(hash32 == 0x69689497ec6c9f63ull);
    CHECK(hash64 == 0x3604d83660d8a335ull);
}

// Each lane gets its own argument, so a batch that mixed lanes up or computed one lane and copied
// it would fail.
void check_lanes(const Vec4& x) {
    const Vec4 packed = math::tan(x);
    CAPTURE(x.x);
    CAPTURE(x.y);
    CAPTURE(x.z);
    CAPTURE(x.w);
    CHECK(std::bit_cast<u32>(packed.x) == std::bit_cast<u32>(math::tan(x.x)));
    CHECK(std::bit_cast<u32>(packed.y) == std::bit_cast<u32>(math::tan(x.y)));
    CHECK(std::bit_cast<u32>(packed.z) == std::bit_cast<u32>(math::tan(x.z)));
    CHECK(std::bit_cast<u32>(packed.w) == std::bit_cast<u32>(math::tan(x.w)));
}

void check_lanes(const Vec2d& x) {
    const Vec2d packed = math::tan(x);
    CAPTURE(x.x);
    CAPTURE(x.y);
    CHECK(std::bit_cast<u64>(packed.x) == std::bit_cast<u64>(math::tan(x.x)));
    CHECK(std::bit_cast<u64>(packed.y) == std::bit_cast<u64>(math::tan(x.y)));
}

template <class Word, usize Count>
Word arg_at(const std::array<TanOracleCase<Word>, Count>& cases, usize index) {
    return cases[index % Count].arg;
}

TEST_CASE("batch_tan_matches_scalar_on_oracle_arguments_in_every_lane") {
    for (usize i = 0; i < tan_oracle_32.size(); ++i) {
        check_lanes(Vec4{.x = std::bit_cast<f32>(arg_at(tan_oracle_32, i)),
                         .y = std::bit_cast<f32>(arg_at(tan_oracle_32, i + 1)),
                         .z = std::bit_cast<f32>(arg_at(tan_oracle_32, i + 2)),
                         .w = std::bit_cast<f32>(arg_at(tan_oracle_32, i + 3))});
    }
    for (usize i = 0; i < tan_oracle_64.size(); ++i) {
        check_lanes(Vec2d{.x = std::bit_cast<f64>(arg_at(tan_oracle_64, i)),
                          .y = std::bit_cast<f64>(arg_at(tan_oracle_64, i + 1))});
    }
}

TEST_CASE("batch_tan_matches_scalar_on_pseudo_random_inputs_in_every_lane") {
    MathRandom random(0x7a11ceu);
    for (u32 i = 0; i < 62500; ++i) {
        check_lanes(Vec4{.x = std::bit_cast<f32>(random.next_u32()),
                         .y = std::bit_cast<f32>(random.next_u32()),
                         .z = std::bit_cast<f32>(random.next_u32()),
                         .w = std::bit_cast<f32>(random.next_u32())});
        check_lanes(Vec2d{.x = static_cast<f64>(random.next_f32_unit() * 6.25f - 3.125f),
                          .y = static_cast<f64>(random.next_f32_unit() * 6.25f - 3.125f)});
    }
}

// Mixed lanes straddle poles, reduction cells and the short-product cutoff on both sides.
TEST_CASE("tan_span_tracks_scalar_across_many_turns") {
    std::array<f64, 67> values{}, out{};
    const auto check = [&] {
        math::tan(values, out);
        for (usize i = 0; i < out.size(); ++i) {
            REQUIRE(std::bit_cast<u64>(out[i]) == std::bit_cast<u64>(math::tan(values[i])));
        }
    };
    for (int k = -82; k <= 82; ++k) {
        const f64 pole_or_zero = static_cast<f64>(k) * 0x1.921fb54442d18p+0;
        for (usize i = 0; i < 64; ++i) {
            const f64 cell = pole_or_zero + (static_cast<int>(i / 8) - 4) * 0x1.921fb54442d18p-9;
            constexpr f64 offsets[] = {0, 0x1p-23, -0x1p-23, 0x1p-15};
            const f64 x = cell + offsets[i % 4] * 0x1.921fb54442d18p+2;
            values[i] = std::nextafter(x, x + (i % 8 < 4 ? 1.0 : -1.0));
        }
        values[64] = 256.0;
        values[65] = std::nextafter(-256.0, -257.0);
        values[66] = pole_or_zero;
        check();
    }
}

#ifndef COGITAR_NO_TEST_TIMINGS
TEST_CASE("tan_scalar_versus_batch_throughput_reports_only") {
    std::array<f32, 4096> inputs{};
    MathRandom random(0xA5u);
    for (usize i = 0; i < inputs.size(); ++i) {
        inputs[i] = std::bit_cast<f32>(random.next_u32());
    }
    constexpr usize loops = 20000;
    const auto scalar_ns = [&] {
        const auto start = std::chrono::steady_clock::now();
        f32 sink = 0;
        for (usize outer = 0; outer < loops; ++outer) {
            for (const f32 x : inputs) {
                sink += math::tan(x);
            }
        }
        volatile auto keep = sink; (void)keep;
        return std::chrono::duration<double, std::nano>(
                   std::chrono::steady_clock::now() - start)
            .count() /
               static_cast<double>(loops * inputs.size());
    }();
    const auto batch_ns = [&] {
        const auto start = std::chrono::steady_clock::now();
        f32 sink = 0;
        for (usize outer = 0; outer < loops; ++outer) {
            for (usize i = 0; i + 3 < inputs.size(); i += 4) {
                const Vec4 v = math::tan(Vec4{.x = inputs[i],
                                        .y = inputs[i + 1],
                                        .z = inputs[i + 2],
                                        .w = inputs[i + 3]});
                sink += v.x + v.y + v.z + v.w;
            }
        }
        volatile auto keep = sink; (void)keep;
        return std::chrono::duration<double, std::nano>(
                   std::chrono::steady_clock::now() - start)
            .count() /
               static_cast<double>(loops * (inputs.size() / 4));
    }();
    std::println("tan f32 scalar {:.3f} ns vs batch {:.3f} ns (report only)", scalar_ns, batch_ns);
}
#endif

} // namespace
