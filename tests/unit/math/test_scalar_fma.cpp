#include "base/cpu/tier.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/transcendental.hpp"
#include "cogitar/math/vec.hpp"
#include "hx/test/test.hpp"
#include "oracle_cases.hpp"
#include "oracle_pow_cases.hpp"
#include "sample_random.hpp"
#include "scalar_kernels.hpp"
#include "tan_oracle_cases.hpp"

#include <array>
#include <bit>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <ostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace hx;
using math::detail::ScalarKernels;

namespace inverse_trig {

constexpr std::array names{"asin", "acos", "atan", "atan2"};

struct ReplayDigests {
    u64 combined;
    std::array<u64, names.size()> functions;
};

template <class Word>
struct HardCase {
    const char* label;
    usize op;
    Word y, x, expected;
};

#include "inverse_trig_replay.inc"

}

constexpr usize random_count = usize{1} << 18;

template <class Float>
struct Bits;

template <>
struct Bits<f32> {
    using Word = u32;
    static constexpr int exponent_shift = 23;
    static constexpr Word sign_mantissa = 0x807fffffu;
    static constexpr Word exponent_bias = 127;
};

template <>
struct Bits<f64> {
    using Word = u64;
    static constexpr int exponent_shift = 52;
    static constexpr Word sign_mantissa = 0x800fffffffffffffull;
    static constexpr Word exponent_bias = 1023;
};

template <class Float>
using Word = typename Bits<Float>::Word;

template <class Float>
Word<Float> random_word(test::MathRandom& random) {
    if constexpr (sizeof(Float) == 4) {
        return random.next_u32();
    } else {
        return (u64{random.next_u32()} << 32u) | random.next_u32();
    }
}

// Every kernel has its own fast path for small, moderate and huge arguments and for |x| < 1, so
// the samples cover each exponent band as well as raw bit patterns.
template <class Float>
Float sample(test::MathRandom& random, usize index) {
    using B = Bits<Float>;
    const Word<Float> word = random_word<Float>(random);
    const Word<Float> bias = B::exponent_bias;
    Word<Float> exponent = 0;
    switch (index % 4) {
    case 0:
        return std::bit_cast<Float>(word);
    case 1:
        exponent = bias - 40 + static_cast<Word<Float>>(random.next_u32() % 80u);
        break;
    case 2:
        exponent = bias - 1 - static_cast<Word<Float>>(random.next_u32() % 60u);
        break;
    default:
        exponent = bias - 2 + static_cast<Word<Float>>(random.next_u32() % 4u);
        break;
    }
    return std::bit_cast<Float>((word & B::sign_mantissa) | (exponent << B::exponent_shift));
}

template <class Float>
std::vector<Float> edge_values() {
    using limits = std::numeric_limits<Float>;
    const std::array<Float, 22> magnitudes{
        Float{0},           Float{1},
        Float{0.5},         Float{2},
        Float{3},           Float{0.75},
        limits::min(),      limits::denorm_min(),
        limits::max(),      limits::epsilon(),
        limits::infinity(), limits::quiet_NaN(),
        Float{1} - limits::epsilon() / 2,
        Float{1} + limits::epsilon(),
        static_cast<Float>(1.5707963267948966),
        static_cast<Float>(3.141592653589793),
        static_cast<Float>(6.283185307179586),
        static_cast<Float>(0.7853981633974483),
        static_cast<Float>(88.72283905206835),
        static_cast<Float>(709.782712893384),
        static_cast<Float>(1e22),
        static_cast<Float>(0x1p-26),
    };
    std::vector<Float> values;
    for (const Float magnitude : magnitudes) {
        values.push_back(magnitude);
        values.push_back(-magnitude);
    }
    return values;
}

template <class Float>
std::vector<Float> unary_inputs() {
    std::vector<Float> values = edge_values<Float>();
    const auto add_word = [&](Word<Float> word) { values.push_back(std::bit_cast<Float>(word)); };
    if constexpr (sizeof(Float) == 4) {
        for (const auto& c : test::oracle_32) add_word(c.arg);
        for (const auto& c : test::tan_oracle_32) add_word(c.arg);
        for (const auto& c : inverse_trig::hard_mpfr_32) add_word(c.y);
        for (const auto& c : inverse_trig::windows_fma_mpfr_32) add_word(c.y);
    } else {
        for (const auto& c : test::oracle_64) add_word(c.arg);
        for (const auto& c : test::tan_oracle_64) add_word(c.arg);
        for (const auto& c : inverse_trig::hard_mpfr_64) add_word(c.y);
        for (const auto& c : inverse_trig::windows_fma_mpfr_64) add_word(c.y);
    }
    test::MathRandom random(sizeof(Float) == 4 ? 0x5ca1ab1eu : 0x0ddba11u);
    for (usize index = 0; index < random_count; ++index) values.push_back(sample<Float>(random, index));
    return values;
}

template <class Float>
struct Pair {
    Float first;
    Float second;
};

template <class Float>
std::vector<Pair<Float>> pair_inputs() {
    std::vector<Pair<Float>> values;
    const std::vector<Float> edges = edge_values<Float>();
    for (const Float a : edges) {
        for (const Float b : edges) values.push_back({a, b});
    }
    const auto add = [&](Word<Float> a, Word<Float> b) {
        values.push_back({std::bit_cast<Float>(a), std::bit_cast<Float>(b)});
    };
    if constexpr (sizeof(Float) == 4) {
        for (const auto& c : test::oracle_pow_32) add(c.x, c.y);
        for (const auto& c : inverse_trig::hard_mpfr_32) add(c.y, c.x);
    } else {
        for (const auto& c : test::oracle_pow_64) add(c.x, c.y);
        for (const auto& c : inverse_trig::hard_mpfr_64) add(c.y, c.x);
    }
    test::MathRandom random(sizeof(Float) == 4 ? 0xfeedf00du : 0xbead5eedu);
    for (usize index = 0; index < random_count; ++index) {
        values.push_back({sample<Float>(random, index), sample<Float>(random, index / 4)});
    }
    return values;
}

// A NaN result's payload depends on which operand of a commutative add the compiler puts first,
// which differs between ISA targets, so NaN compares by class; the public functions canonicalise it.
template <class Float>
bool same_result(Float want, Float got) {
    if (want != want || got != got) return want != want && got != got;
    return std::bit_cast<Word<Float>>(want) == std::bit_cast<Word<Float>>(got);
}

template <class Float, class Baseline, class Fused>
void check_unary(const char* name, Baseline baseline, Fused fused) {
    usize mismatches = 0;
    for (const Float x : unary_inputs<Float>()) {
        const Float want = baseline(x);
        const Float got = fused(x);
        if (same_result(want, got)) continue;
        if (++mismatches > 4) continue;
        CAPTURE(std::string(name));
        CAPTURE(std::bit_cast<Word<Float>>(x));
        CHECK(std::bit_cast<Word<Float>>(got) == std::bit_cast<Word<Float>>(want));
    }
    CAPTURE(std::string(name));
    CHECK(mismatches == 0);
}

template <class Float, class Baseline, class Fused>
void check_binary(const char* name, Baseline baseline, Fused fused) {
    usize mismatches = 0;
    for (const auto [a, b] : pair_inputs<Float>()) {
        const Float want = baseline(a, b);
        const Float got = fused(a, b);
        if (same_result(want, got)) continue;
        if (++mismatches > 4) continue;
        CAPTURE(std::string(name));
        CAPTURE(std::bit_cast<Word<Float>>(a));
        CAPTURE(std::bit_cast<Word<Float>>(b));
        CHECK(std::bit_cast<Word<Float>>(got) == std::bit_cast<Word<Float>>(want));
    }
    CAPTURE(std::string(name));
    CHECK(mismatches == 0);
}

bool build_has_fma_copy() {
#if defined(HX_CPU_X86) && HX_X86_LEVEL < 3 && !defined(HX_SIMD_FORCE_SCALAR)
    return true;
#else
    return false;
#endif
}

bool build_is_level_3() {
#if defined(HX_CPU_X86) && HX_X86_LEVEL >= 3
    return true;
#else
    return false;
#endif
}

template <class Word>
struct Witness {
    std::string_view name;
    Word a;
    Word b;
    Word expected;
};

// Inputs where the kernels with an unfused fma return a different result, with the MPFR result
// (rounded from 256 and 512 bits, which agree). An exhaustive search finds no such f32 input for
// sin, tan, exp, log, asin, acos or atan: an unfused fma never changes those results.
constexpr std::array<Witness<u32>, 5> witnesses_32{{
    {"cos", 0x39ddb3d7u, 0, 0x3f7fffffu},
    {"cos", 0xb9ddb3d7u, 0, 0x3f7fffffu},
    {"atan2", 0x3ed33d1eu, 0x3efb8d45u, 0x3f32d179u},
    {"pow", 0x3f520b69u, 0x40849dc7u, 0x3ee181c7u},
    {"pow", 0x3d8815f5u, 0xc12e3f5fu, 0x54c1f0b6u},
}};

constexpr std::array<Witness<u64>, 16> witnesses_64{{
    {"sin", 0xc102224b4f1d6f5bull, 0, 0xbfb03907f07506f5ull},
    {"sin", 0x4018c9f92eea52baull, 0, 0xbfb5f99ad1c4dc42ull},
    {"cos", 0x3fc22ab7bfc6fa2dull, 0, 0x3fefada130e3dbd4ull},
    {"cos", 0xc0790f8c929ad2c1ull, 0, 0x3fda0622624663deull},
    {"tan", 0xc064e739761c74f9ull, 0, 0xbfec24955f0b14c5ull},
    {"tan", 0xbe7af96b616ba615ull, 0, 0xbe7af96b616ba62full},
    {"asin", 0xbfe30be8738382e7ull, 0, 0xbfe4668e44f017abull},
    {"asin", 0x3fb1f811f72d444eull, 0, 0x3fb1fbdb1b351f24ull},
    {"acos", 0x3fda848efce8f1daull, 0, 0x3ff24c1876811113ull},
    {"acos", 0xbfcf6815a16ea488ull, 0, 0x3ffd195c22c7911full},
    {"atan", 0x3fd4fbed80aba83dull, 0, 0x3fd446f6fa939080ull},
    {"atan", 0xbfc0e7d1d5648063ull, 0, 0xbfc0ceea5897a95bull},
    {"atan2", 0xbf0566aabc8a685dull, 0x3fc1e2cc989bb5c3ull, 0xbf3324fbc3c67469ull},
    {"atan2", 0xbffbc2ac345243f4ull, 0x414823d75d33bef5ull, 0xbea2664dd5723333ull},
    {"pow", 0x4030d42e10191d96ull, 0x402b7800f7ddb325ull, 0x436ea8cad76fc38dull},
    {"pow", 0x3f919000a38d0f2cull, 0x40292bdd1043d0ddull, 0x3b5219513c31791aull},
}};

struct PairWitness {
    u64 x, y, sin_x, sin_y;
};

constexpr std::array<PairWitness, 2> sin_pair_witnesses{{
    {0x3f74a49af5821d2cull, 0x3ffc139384af8961ull, 0x3f74a4953b66755cull, 0x3fef75bdf7e26927ull},
    {0xbeff792ef4875bb2ull, 0x40171a4120ce7470ull, 0xbeff792ef4730f95ull, 0xbfdf1b2f7dd4de8cull},
}};

template <class Float>
Float call_public(std::string_view name, Float a, Float b) {
    if (name == "sin") return math::sin(a);
    if (name == "cos") return math::cos(a);
    if (name == "tan") return math::tan(a);
    if (name == "asin") return math::asin(a);
    if (name == "acos") return math::acos(a);
    if (name == "atan") return math::atan(a);
    if (name == "atan2") return math::atan2(a, b);
    REQUIRE(name == "pow");
    return math::pow(a, b);
}

template <class Float, class Word, usize Count>
void check_witnesses(const std::array<Witness<Word>, Count>& witnesses) {
    for (const auto& w : witnesses) {
        const Float got = call_public<Float>(w.name, std::bit_cast<Float>(w.a), std::bit_cast<Float>(w.b));
        CAPTURE(std::string(w.name));
        CAPTURE(w.a);
        CAPTURE(w.b);
        CHECK(std::bit_cast<Word>(got) == w.expected);
    }
}

}

// A payload leak can escape numerical comparisons and still change a replay.
TEST_CASE("scalar_trig_and_power_discard_nan_sign_and_payload") {
    const cpu::ScopedFpExceptionMask exceptions;
    constexpr u32 quiet32 = 0x7fc00000u;
    constexpr u64 quiet64 = 0x7ff8000000000000ull;
    for (const f32 x : {std::bit_cast<f32>(0xffc12345u), std::bit_cast<f32>(0x7f800001u),
                        -std::numeric_limits<f32>::infinity()}) {
        CHECK(std::bit_cast<u32>(math::sin(x)) == quiet32);
        CHECK(std::bit_cast<u32>(math::cos(x)) == quiet32);
        CHECK(std::bit_cast<u32>(math::asin(x)) == quiet32);
        CHECK(std::bit_cast<u32>(math::acos(x)) == quiet32);
    }
    for (const f64 x : {std::bit_cast<f64>(0xfff8123456789abcull),
                        std::bit_cast<f64>(0x7ff0000000000001ull)}) {
        CHECK(std::bit_cast<u64>(math::tan(x)) == quiet64);
        CHECK(std::bit_cast<u64>(math::atan2(x, 2.0)) == quiet64);
        CHECK(std::bit_cast<u64>(math::atan2(2.0, x)) == quiet64);
        CHECK(std::bit_cast<u64>(math::pow(x, 2.0)) == quiet64);
        CHECK(std::bit_cast<u64>(math::pow(2.0, x)) == quiet64);
    }
    CHECK(std::bit_cast<u64>(math::tan(std::numeric_limits<f64>::infinity())) == quiet64);
}

TEST_CASE("scalar_fma_copy_returns_the_baseline_bits_for_every_kernel") {
    const ScalarKernels* baseline = math::detail::scalar_kernels(false);
    const ScalarKernels* fused = math::detail::scalar_kernels(true);
    if (baseline == nullptr || fused == nullptr) {
        MESSAGE("SKIP: this build or CPU has only one copy of the kernels");
        return;
    }
    CHECK_FALSE(baseline->hardware_fma);
    REQUIRE(fused->hardware_fma);
    REQUIRE(fused != baseline);

    check_unary<f32>("sinf", baseline->sin_f32, fused->sin_f32);
    check_unary<f32>("cosf", baseline->cos_f32, fused->cos_f32);
    check_unary<f32>("tanf", baseline->tan_f32, fused->tan_f32);
    check_unary<f32>("expf", baseline->exp_f32, fused->exp_f32);
    check_unary<f32>("logf", baseline->log_f32, fused->log_f32);
    check_unary<f32>("asinf", baseline->asin_f32, fused->asin_f32);
    check_unary<f32>("acosf", baseline->acos_f32, fused->acos_f32);
    check_unary<f32>("atanf", baseline->atan_f32, fused->atan_f32);
    check_binary<f32>("atan2f", baseline->atan2_f32, fused->atan2_f32);
    check_binary<f32>("powf", baseline->pow_f32, fused->pow_f32);
    check_unary<f64>("sin", baseline->sin_f64, fused->sin_f64);
    check_unary<f64>("cos", baseline->cos_f64, fused->cos_f64);
    check_unary<f64>("tan", baseline->tan_f64, fused->tan_f64);
    check_unary<f64>("asin", baseline->asin_f64, fused->asin_f64);
    check_unary<f64>("acos", baseline->acos_f64, fused->acos_f64);
    check_unary<f64>("atan", baseline->atan_f64, fused->atan_f64);
    check_binary<f64>("atan2", baseline->atan2_f64, fused->atan2_f64);
    check_binary<f64>("pow", baseline->pow_f64, fused->pow_f64);

    check_unary<f32>("sincosf sine", [&](f32 x) { return baseline->sincos_f32(x).sine; },
                     [&](f32 x) { return fused->sincos_f32(x).sine; });
    check_unary<f32>("sincosf cosine", [&](f32 x) { return baseline->sincos_f32(x).cosine; },
                     [&](f32 x) { return fused->sincos_f32(x).cosine; });
    check_binary<f64>("sin pair first",
                      [&](f64 a, f64 b) { return baseline->sin_pair_f64(a, b).first; },
                      [&](f64 a, f64 b) { return fused->sin_pair_f64(a, b).first; });
    check_binary<f64>("sin pair second",
                      [&](f64 a, f64 b) { return baseline->sin_pair_f64(a, b).second; },
                      [&](f64 a, f64 b) { return fused->sin_pair_f64(a, b).second; });
}

TEST_CASE("scalar_kernels_use_the_fma_copy_exactly_when_the_tier_allows_it") {
    const bool host_has_v3 = cpu::kernel_tier_supported_on_host(cpu::KernelTier::avx2);
    const bool copy_available = build_has_fma_copy() && host_has_v3;
    const ScalarKernels& selected = math::detail::scalar_dispatch();
    CHECK(&selected == math::detail::scalar_kernels(selected.hardware_fma));
    if (build_is_level_3()) {
        // The only copy is the FMA build, and the start-up check already refused older CPUs.
        CHECK(selected.hardware_fma);
        CHECK(math::detail::scalar_kernels(false) == nullptr);
        return;
    }
    CHECK((math::detail::scalar_kernels(true) != nullptr) == copy_available);

    const auto forced = cpu::parse_kernel_tier_name(std::getenv("COGITAR_FORCE_TIER"));
    if (!copy_available || forced == cpu::KernelTier::scalar || forced == cpu::KernelTier::sse4_2) {
        CHECK_FALSE(selected.hardware_fma);
    } else {
        // Unforced, or forced to AVX2 or AVX-512, which a v3 host clamps to its best tier.
        CHECK(selected.hardware_fma);
    }
}

// Runs under every forced tier, so each route the public functions can take meets the witnesses.
TEST_CASE("public_functions_round_correctly_where_an_unfused_fma_would_not") {
    check_witnesses<f32>(witnesses_32);
    check_witnesses<f64>(witnesses_64);

    // sincosf: its cosine shares the cos witness, reached through the quaternion constructor.
    for (const u32 word : {0x39ddb3d7u, 0xb9ddb3d7u}) {
        const f32 half_angle = std::bit_cast<f32>(word);
        const math::Quat q = math::quat_from_axis_angle(math::Vec3{0.0f, 0.0f, 1.0f}, 2.0f * half_angle);
        CAPTURE(word);
        CHECK(std::bit_cast<u32>(q.z) == word);
        CHECK(std::bit_cast<u32>(q.w) == 0x3f7fffffu);
    }

    // The sine pair behind double slerp goes through the same table the public functions read.
    const auto sin_pair = math::detail::scalar_dispatch().sin_pair_f64;
    for (const PairWitness& w : sin_pair_witnesses) {
        const CogitarSinPairF64 pair = sin_pair(std::bit_cast<f64>(w.x), std::bit_cast<f64>(w.y));
        CAPTURE(w.x);
        CAPTURE(w.y);
        CHECK(std::bit_cast<u64>(pair.first) == w.sin_x);
        CHECK(std::bit_cast<u64>(pair.second) == w.sin_y);
    }
}
