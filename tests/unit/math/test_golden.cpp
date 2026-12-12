#include "fp_oracle.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/world_position.hpp"
#include "hx/test/test.hpp"
#include "oracle_cases.hpp"

#if defined(HX_TEST_FP_CONTRACTION_REQUIRES_FMA)
#include "cogitar/base/cpu.hpp"
#endif

#include <array>
#include <bit>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <iterator>

namespace {

using namespace hx;
using namespace hx::math;
using namespace hx::test;

// Word-wise FNV-style folding avoids hashing native byte order or padding.
constexpr u64 hash_begin = 14695981039346656037ull;
constexpr usize exp_slot = 2;
constexpr usize log_slot = 3;

void hash_word(u64& hash, u64 word) {
    hash = (hash ^ word) * 1099511628211ull;
}

template <class Float, class Word, usize Count>
void hash_transcendentals(u64& hash, const std::array<OracleCase<Word>, Count>& cases) {
    for (const auto& entry : cases) {
        const auto input = std::bit_cast<Float>(entry.arg);
        for (usize op = 0; op < std::size(transcendental_functions<Float>); ++op) {
            // Keep independent digests so one set of kernels cannot rebaseline another.
            const Word bits = sizeof(Float) == sizeof(f64) && (op == exp_slot || op == log_slot)
                                  ? entry.expected[op]
                                  : std::bit_cast<Word>(transcendental_functions<Float>[op](input));
            hash_word(hash, bits);
        }
    }
}

void hash_vec(u64& hash, Vec3 vector) {
    hash_word(hash, std::bit_cast<u32>(vector.x));
    hash_word(hash, std::bit_cast<u32>(vector.y));
    hash_word(hash, std::bit_cast<u32>(vector.z));
}

TEST_CASE("scalar_oracle_matches_the_committed_cross_platform_hash") {
    u64 hash = hash_begin;
    hash_transcendentals<f32>(hash, oracle_32);
    hash_transcendentals<f64>(hash, oracle_64);
    const WorldPosition position{.x_m = 0x1p24 + 1, .y_m = -0x1p24 - 3, .z_m = 0.25};
    const WorldPosition origin{.x_m = 0x1p24, .y_m = -0x1p24, .z_m = 0.0};
    hash_vec(hash, to_relative(position, origin));
    const HiLo parts = split_hi_lo(position);
    hash_vec(hash, parts.hi);
    hash_vec(hash, parts.lo);

    const Quat a{.x = 1.0f, .y = 0.0f, .z = 0.0f, .w = 0.0f};
    const Quat b{.x = 0.0f, .y = 1.0f, .z = 0.0f, .w = 0.0f};
    const Quat result = a * b;
    hash_vec(hash, {.x = result.x, .y = result.y, .z = result.z});
    hash_word(hash, std::bit_cast<u32>(result.w));

    // Separate rounding cancels the row; contraction leaves a -2^-26 residual.
    Mat4x4 matrix = mat4x4_identity;
    matrix.columns[0].x = -1.0f;
    matrix.columns[1].x = 0x1.0008p0f;
    const Vec4 projected = matrix * Vec4{.x = 1.0f, .y = 0x1.fffp-1f, .z = 0.0f, .w = 1.0f};
    hash_word(hash, std::bit_cast<u32>(projected.x));
    CHECK(hash == 0xe62b6c38114f99b5ull);
}

TEST_CASE("arm_binary64_oracles_match_the_committed_cross_platform_hashes") {
    u64 exp_hash = hash_begin;
    u64 log_hash = hash_begin;
    for (const auto& entry : oracle_64) {
        const auto input = std::bit_cast<f64>(entry.arg);
        hash_word(exp_hash, std::bit_cast<u64>(math::exp(input)));
        hash_word(log_hash, std::bit_cast<u64>(math::log(input)));
    }
    CHECK(exp_hash == 0xaaa5c25640f0479bull);
    CHECK(log_hash == 0x5052b99594e61fbbull);
}

TEST_CASE("scalar_oracle_golden_hash_rejects_contraction") {
#if defined(HX_TEST_FP_CONTRACTION_REQUIRES_FMA)
    const cpu::FeatureSet features = cpu::features();
    HX_REQUIRE(features.has(cpu::Feature::avx));
    HX_REQUIRE(features.has(cpu::Feature::fma));
#endif
    // Exact product = 1 - 2^-26. Rounding it alone gives 1, so the unfused sum is +0.
    constexpr f32 a = 0x1.0008p0f;
    constexpr f32 b = 0x1.fffp-1f;
    constexpr f32 c = -1.0f;
    const u32 word = std::bit_cast<u32>(fp::contraction_witness(a, b, c));
    const u32 fused = std::bit_cast<u32>(std::fma(a, b, c));
    std::printf("contraction witness: %08" PRIx32 " (unfused 00000000, fused %08" PRIx32 ")\n",
                word, fused);
    u64 hash = hash_begin;
    hash_word(hash, word);
    CHECK(fused == 0xB2800000);
    CHECK(hash == 0xAF63BD4C8601B7DFull);
}

}
