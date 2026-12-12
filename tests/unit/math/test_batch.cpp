#include "base/cpu/tier.hpp"
#include "batch_tiers.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace hx;
using hx::math::detail::BatchKernels;
using hx::test::tiers_under_test;

using F32Scalar = f32 (*)(f32) noexcept;
using F64Scalar = f64 (*)(f64) noexcept;

struct Function {
    const char* name;
    F32Scalar scalar_f32;
    F64Scalar scalar_f64;
    CogitarBatchF32* BatchKernels::* batch_f32;
    CogitarBatchF64* BatchKernels::* batch_f64;
    void (*api_f32)(std::span<const f32>, std::span<f32>) noexcept;
    void (*api_f64)(std::span<const f64>, std::span<f64>) noexcept;
    // Exponent ranges that cover the SIMD paths and their borders.
    int low_exponent, high_exponent;
    bool positive_only;
};

template <class T, T (*op)(T) noexcept>
T call(T x) noexcept {
    return op(x);
}

template <class T, void (*op)(std::span<const T>, std::span<T>) noexcept>
void api(std::span<const T> in, std::span<T> out) noexcept {
    op(in, out);
}

#define FUNCTION(fn, low, high, positive)                                                      \
    Function {                                                                                 \
        #fn, call<f32, math::fn>, call<f64, math::fn>, &BatchKernels::fn##_f32,                \
            &BatchKernels::fn##_f64, api<f32, math::fn>, api<f64, math::fn>, low, high, positive \
    }

const std::array functions{
    FUNCTION(sin, -30, 34, false), FUNCTION(cos, -30, 34, false), FUNCTION(tan, -30, 34, false),
    FUNCTION(exp, -60, 11, false), FUNCTION(log, -130, 130, true),
    FUNCTION(asin, -30, 0, false), FUNCTION(acos, -30, 0, false), FUNCTION(atan, -30, 60, false),
};

// COGITAR_SWEEP_SCALE shrinks the sweeps for emulated runs, for example 0.01; the edge cases
// always run. Unoptimised builds default to 0.01, because ten million inputs per case took minutes
// there; Release keeps the full count.
usize sweep_total() {
    constexpr usize full = 10'000'000;
#ifdef NDEBUG
    constexpr f64 default_scale = 1.0;
#else
    constexpr f64 default_scale = 0.01;
#endif
    f64 scale = default_scale;
    const char* text = std::getenv("COGITAR_SWEEP_SCALE");
    if (text != nullptr && text[0] != '\0') scale = std::strtod(text, nullptr);
    REQUIRE(scale > 0.0);
    REQUIRE(scale <= 1.0);
    const usize total = std::max<usize>(static_cast<usize>(static_cast<f64>(full) * scale), 4096);
    MESSAGE("sweep inputs per case: " << total);
    return total;
}

template <class Float>
struct Traits;

template <>
struct Traits<f32> {
    using Bits = u32;
    static constexpr int mantissa_bits = 23;
    static constexpr int bias = 127;
    static CogitarBatchF32* BatchKernels::* member(const Function& f) { return f.batch_f32; }
    static F32Scalar scalar(const Function& f) { return f.scalar_f32; }
    static auto api(const Function& f) { return f.api_f32; }
    // Includes the CORE-MATH exception-table arguments and a Windows fmaf witness.
    static constexpr std::array<u32, 30> edges{
        0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x807fffffu,
        0x00800000u, 0x80800000u, 0x3f800000u, 0xbf800000u, 0x7f800000u, 0xff800000u,
        0x7fc00000u, 0xffc00001u, 0x7f800001u, 0x7f7fffffu, 0xff7fffffu, 0x39800000u,
        0x397fffffu, 0x4c800000u, 0x4c800001u, 0x4d800000u, 0x3f3adc51u, 0x3fa7832au,
        0x46199998u, 0x4096cbe4u, 0x3f8a1f62u, 0x42b17217u, 0x42b17218u, 0x8266cd75u,
    };
};

template <>
struct Traits<f64> {
    using Bits = u64;
    static constexpr int mantissa_bits = 52;
    static constexpr int bias = 1023;
    static CogitarBatchF64* BatchKernels::* member(const Function& f) { return f.batch_f64; }
    static F64Scalar scalar(const Function& f) { return f.scalar_f64; }
    static auto api(const Function& f) { return f.api_f64; }
    // Includes a Windows fma witness.
    static constexpr std::array<u64, 24> edges{
        0x0000000000000000u, 0x8000000000000000u, 0x0000000000000001u, 0x8000000000000001u,
        0x000fffffffffffffu, 0x0010000000000000u, 0x3ff0000000000000u, 0xbff0000000000000u,
        0x7ff0000000000000u, 0xfff0000000000000u, 0x7ff8000000000000u, 0xfff8000000000001u,
        0x7ff0000000000001u, 0x7fefffffffffffffu, 0xffefffffffffffffu, 0x3e50000000000000u,
        0x3e4fffffffffffffu, 0x41e0000000000000u, 0x41dfffffffffffffu, 0x4080000000000000u,
        0x407fffffffffffffu, 0x3fee000000000000u, 0x3ff1090000000000u, 0x8026c325d5780de9u,
    };
};

template <class Float>
Float random_value(test::MathRandom& random, const Function& f) {
    using Bits = typename Traits<Float>::Bits;
    constexpr int mantissa_bits = Traits<Float>::mantissa_bits;
    const u64 raw = (u64{random.next_u32()} << 32) | random.next_u32();
    const u32 choice = random.next_u32() % 4;
    if (choice == 0) return std::bit_cast<Float>(static_cast<Bits>(raw));
    if (choice == 1 && f.positive_only) {
        // Values near 1 take log's separate polynomial.
        const Float offset = static_cast<Float>(static_cast<f64>(random.next_u32()) * 0x1p-35);
        return random.next_u32() % 2 == 0 ? Float{1} + offset : Float{1} - offset;
    }
    const int span = f.high_exponent - f.low_exponent + 1;
    const int exponent = f.low_exponent + static_cast<int>(random.next_u32() % static_cast<u32>(span));
    const int biased = std::clamp(exponent + Traits<Float>::bias, 1, 2 * Traits<Float>::bias);
    const Bits mantissa = static_cast<Bits>(raw) & ((Bits{1} << mantissa_bits) - 1);
    const Bits sign = (!f.positive_only && (raw >> 63) != 0) ? Bits{1} << (sizeof(Bits) * 8 - 1) : 0;
    return std::bit_cast<Float>(static_cast<Bits>(sign | (Bits(biased) << mantissa_bits) | mantissa));
}

template <class Float>
usize count_mismatches(std::span<const Float> in, std::span<const Float> expected,
                       std::span<const Float> actual, const char* name, const BatchKernels& kernels) {
    using Bits = typename Traits<Float>::Bits;
    usize mismatches = 0;
    for (usize i = 0; i < in.size(); ++i) {
        if (std::bit_cast<Bits>(expected[i]) == std::bit_cast<Bits>(actual[i])) continue;
        if (++mismatches <= 3) {
            CAPTURE(std::string(name));
            CAPTURE(static_cast<int>(kernels.tier));
            CAPTURE(std::bit_cast<Bits>(in[i]));
            CAPTURE(std::bit_cast<Bits>(expected[i]));
            CAPTURE(std::bit_cast<Bits>(actual[i]));
            CHECK(std::bit_cast<Bits>(expected[i]) == std::bit_cast<Bits>(actual[i]));
        }
    }
    return mismatches;
}

template <class Float>
void sweep(const Function& f, u32 seed) {
    const usize total = sweep_total();
    constexpr usize chunk = 1 << 16;
    const auto tiers = tiers_under_test();
    REQUIRE(!tiers.empty());
    test::MathRandom random(seed);
    std::vector<Float> in(chunk), expected(chunk), actual(chunk);
    std::vector<usize> mismatches(tiers.size());
    const auto scalar = Traits<Float>::scalar(f);
    for (usize done = 0; done < total; done += chunk) {
        const usize count = std::min(chunk, total - done);
        usize i = 0;
        if (done == 0) {
            for (const auto bits : Traits<Float>::edges) in[i++] = std::bit_cast<Float>(bits);
        }
        for (; i < count; ++i) in[i] = random_value<Float>(random, f);
        for (i = 0; i < count; ++i) expected[i] = scalar(in[i]);
        for (usize t = 0; t < tiers.size(); ++t) {
            (tiers[t]->*Traits<Float>::member(f))(in.data(), actual.data(), count);
            mismatches[t] += count_mismatches<Float>({in.data(), count}, {expected.data(), count},
                                                     {actual.data(), count}, f.name, *tiers[t]);
        }
    }
    for (usize t = 0; t < tiers.size(); ++t) {
        CAPTURE(std::string(f.name));
        CAPTURE(static_cast<int>(tiers[t]->tier));
        CHECK(mismatches[t] == 0);
    }
}

TEST_CASE("batch_f32_matches_scalar_bit_for_bit_on_ten_million_inputs_per_tier") {
    for (const auto& f : functions) sweep<f32>(f, 0xba7c4u + static_cast<u32>(f.name[0]));
}

TEST_CASE("batch_f64_matches_scalar_bit_for_bit_on_ten_million_inputs_per_tier") {
    for (const auto& f : functions) sweep<f64>(f, 0xba7c8u + static_cast<u32>(f.name[1]));
}

// Each length leaves a different tail, and the guards catch writes past the end.
template <class Float>
void check_lengths(const Function& f) {
    using Bits = typename Traits<Float>::Bits;
    constexpr std::array<usize, 6> lengths{0, 1, 7, 15, 17, 1023};
    constexpr usize guard = 4;
    const Float sentinel = std::bit_cast<Float>(static_cast<Bits>(0x5a5a5a5a5a5a5a5aull));
    test::MathRandom random(0x7a115u);
    const auto scalar = Traits<Float>::scalar(f);
    for (const auto* kernels : tiers_under_test()) {
        const auto batch = kernels->*Traits<Float>::member(f);
        for (const usize length : lengths) {
            std::vector<Float> in(length);
            for (usize i = 0; i < length; ++i) {
                // Special values at a few positions send lanes in full blocks and tails to the scalar path.
                in[i] = i % 5 == 3 ? std::bit_cast<Float>(Traits<Float>::edges[i % Traits<Float>::edges.size()])
                                   : random_value<Float>(random, f);
            }
            std::vector<Float> out(length + guard, sentinel);
            batch(in.data(), out.data(), length);
            std::vector<Float> in_place(in);
            in_place.resize(length + guard, sentinel);
            batch(in_place.data(), in_place.data(), length);
            CAPTURE(std::string(f.name));
            CAPTURE(length);
            CAPTURE(static_cast<int>(kernels->tier));
            for (usize i = 0; i < length; ++i) {
                const Bits expected = std::bit_cast<Bits>(scalar(in[i]));
                CHECK(std::bit_cast<Bits>(out[i]) == expected);
                CHECK(std::bit_cast<Bits>(in_place[i]) == expected);
            }
            for (usize i = length; i < length + guard; ++i) {
                CHECK(std::bit_cast<Bits>(out[i]) == std::bit_cast<Bits>(sentinel));
                CHECK(std::bit_cast<Bits>(in_place[i]) == std::bit_cast<Bits>(sentinel));
            }
        }
    }
}

TEST_CASE("batch_handles_every_tail_length_and_in_place_use") {
    for (const auto& f : functions) {
        check_lengths<f32>(f);
        check_lengths<f64>(f);
    }
}

template <class Float>
void check_public_api(const Function& f) {
    using Bits = typename Traits<Float>::Bits;
    test::MathRandom random(0xa91u);
    std::vector<Float> in(333), out(333);
    for (auto& value : in) value = random_value<Float>(random, f);
    Traits<Float>::api(f)(in, out);
    Traits<Float>::api(f)(out, out);
    const auto scalar = Traits<Float>::scalar(f);
    for (usize i = 0; i < in.size(); ++i) {
        CAPTURE(std::string(f.name));
        CHECK(std::bit_cast<Bits>(out[i]) == std::bit_cast<Bits>(scalar(scalar(in[i]))));
    }
}

TEST_CASE("batch_public_functions_dispatch_to_a_matching_tier") {
    const char* forced = std::getenv("COGITAR_FORCE_TIER");
    if (forced != nullptr && forced[0] != '\0') {
        const auto requested = cpu::parse_kernel_tier_name(forced);
        REQUIRE(requested.has_value());
        CHECK(math::batch_kernel_tier() == *requested);
    }
    CHECK(math::detail::batch_kernels(math::batch_kernel_tier()) != nullptr);
#if defined(HX_SIMD_FORCE_SCALAR)
    CHECK(math::batch_kernel_tier() == cpu::KernelTier::scalar);
#endif
    for (const auto& f : functions) {
        check_public_api<f32>(f);
        check_public_api<f64>(f);
    }
}

struct Pair {
    const char* name;
    f32 (*scalar_f32)(f32, f32) noexcept;
    f64 (*scalar_f64)(f64, f64) noexcept;
    CogitarBatch2F32* BatchKernels::* batch_f32;
    CogitarBatch2F64* BatchKernels::* batch_f64;
    void (*api_f32)(std::span<const f32>, std::span<const f32>, std::span<f32>) noexcept;
    void (*api_f64)(std::span<const f64>, std::span<const f64>, std::span<f64>) noexcept;
    Function first, second;
};

template <class T, T (*op)(T, T) noexcept>
T call2(T a, T b) noexcept {
    return op(a, b);
}

template <class T, void (*op)(std::span<const T>, std::span<const T>, std::span<T>) noexcept>
void api2(std::span<const T> a, std::span<const T> b, std::span<T> out) noexcept {
    op(a, b, out);
}

#define PAIR(fn, first_low, first_high, first_positive, second_low, second_high)                 \
    Pair {                                                                                       \
        #fn, call2<f32, math::fn>, call2<f64, math::fn>, &BatchKernels::fn##_f32,                \
            &BatchKernels::fn##_f64, api2<f32, math::fn>, api2<f64, math::fn>,                   \
            Function{#fn, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, first_low,       \
                     first_high, first_positive},                                                \
            Function{#fn, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, second_low,      \
                     second_high, false}                                                         \
    }

const std::array pairs{
    PAIR(atan2, -40, 40, false, -40, 40),
    PAIR(pow, -130, 130, true, -12, 12),
};

template <class Float>
struct PairTraits;

template <>
struct PairTraits<f32> {
    static auto member(const Pair& p) { return p.batch_f32; }
    static auto scalar(const Pair& p) { return p.scalar_f32; }
    static auto api(const Pair& p) { return p.api_f32; }
};

template <>
struct PairTraits<f64> {
    static auto member(const Pair& p) { return p.batch_f64; }
    static auto scalar(const Pair& p) { return p.scalar_f64; }
    static auto api(const Pair& p) { return p.api_f64; }
};

// Integer exponents exercise pow's sign rules for negative bases.
template <class Float>
Float second_value(test::MathRandom& random, const Pair& p) {
    if (p.name[0] == 'p' && random.next_u32() % 8 == 0) {
        return static_cast<Float>(static_cast<i32>(random.next_u32() % 41) - 20);
    }
    return random_value<Float>(random, p.second);
}

// atan2f arguments whose fast result sits within its refinement margin of a rounding boundary.
constexpr std::array<std::array<u32, 2>, 5> atan2f_boundary_witnesses{{
    {0x387b94c2u, 0xc4ebe077u}, {0xbdaffa92u, 0x442f6930u}, {0xc314ff7bu, 0xbcbe281fu},
    {0xbd172d82u, 0x33782eecu}, {0x45fa0439u, 0x4dc38f61u},
}};

// A powf argument pair whose fast result sits within the refinement margin of a rounding boundary.
constexpr std::array<std::array<u32, 2>, 1> powf_boundary_witnesses{{{0x42723ff9u, 0x3eaee47fu}}};

template <class Float>
void sweep_pair(const Pair& p, u32 seed) {
    using Bits = typename Traits<Float>::Bits;
    const usize total = sweep_total();
    constexpr usize chunk = 1 << 16;
    const auto tiers = tiers_under_test();
    REQUIRE(!tiers.empty());
    test::MathRandom random(seed);
    std::vector<Float> a(chunk), b(chunk), expected(chunk), actual(chunk);
    std::vector<usize> mismatches(tiers.size());
    const auto scalar = PairTraits<Float>::scalar(p);
    const auto& edges = Traits<Float>::edges;
    for (usize done = 0; done < total; done += chunk) {
        const usize count = std::min(chunk, total - done);
        usize i = 0;
        if (done == 0) {
            for (const auto first : edges) {
                for (const auto second : edges) {
                    a[i] = std::bit_cast<Float>(first);
                    b[i++] = std::bit_cast<Float>(second);
                }
            }
            if constexpr (std::is_same_v<Float, f32>) {
                using Witnesses = std::span<const std::array<u32, 2>>;
                const Witnesses witnesses = p.name[0] == 'a' ? Witnesses(atan2f_boundary_witnesses)
                                                             : Witnesses(powf_boundary_witnesses);
                for (const auto& w : witnesses) {
                    a[i] = std::bit_cast<f32>(w[0]);
                    b[i++] = std::bit_cast<f32>(w[1]);
                }
            }
        }
        for (; i < count; ++i) {
            a[i] = random_value<Float>(random, p.first);
            b[i] = second_value<Float>(random, p);
        }
        for (i = 0; i < count; ++i) expected[i] = scalar(a[i], b[i]);
        for (usize t = 0; t < tiers.size(); ++t) {
            (tiers[t]->*PairTraits<Float>::member(p))(a.data(), b.data(), actual.data(), count);
            for (i = 0; i < count; ++i) {
                if (std::bit_cast<Bits>(expected[i]) == std::bit_cast<Bits>(actual[i])) continue;
                if (++mismatches[t] <= 3) {
                    CAPTURE(std::string(p.name));
                    CAPTURE(static_cast<int>(tiers[t]->tier));
                    CAPTURE(std::bit_cast<Bits>(a[i]));
                    CAPTURE(std::bit_cast<Bits>(b[i]));
                    CHECK(std::bit_cast<Bits>(expected[i]) == std::bit_cast<Bits>(actual[i]));
                }
            }
        }
    }
    for (usize t = 0; t < tiers.size(); ++t) {
        CAPTURE(std::string(p.name));
        CAPTURE(static_cast<int>(tiers[t]->tier));
        CHECK(mismatches[t] == 0);
    }
}

// One rounding step at a ratio boundary must not change the quadrant or table choice.
TEST_CASE("batch_atan2_keeps_scalar_bits_at_octant_and_ratio_boundaries") {
    for (const auto* kernels : tiers_under_test()) {
        for (const f64 scale : {0x1p-451, 0x1p-450, 1.0, 0x1p450, 0x1p451}) {
            for (int k = 0; k <= 128; ++k) {
                const f64 v = k * 0x1p-7 * scale;
                const f64 below = std::nextafter(v, 0.0);
                const f64 above = std::nextafter(v, scale * 2);
                const std::array y{v, -v, below, -above, scale, -scale, scale, -scale, -0.0};
                const std::array x{scale, -scale, -scale, scale, -below, above, v, -v, -scale};
                std::array<f64, 9> out{};
                kernels->atan2_f64(y.data(), x.data(), out.data(), out.size());
                for (usize i = 0; i < out.size(); ++i) {
                    REQUIRE(std::bit_cast<u64>(out[i]) == std::bit_cast<u64>(math::atan2(y[i], x[i])));
                }
            }
        }
    }
}

// Exercise every log table boundary, cancellation near one and both scale limits.
TEST_CASE("batch_pow_preserves_scalar_bits_across_reductions") {
    for (const auto* kernels : tiers_under_test()) {
        for (int k = 181; k <= 363; ++k) {
            const f64 v = k * 0x1p-8;
            const f64 below = std::nextafter(v, 0.0);
            const f64 above = std::nextafter(v, 2.0);
            for (const f64 e : {0x1p-100, 0.5, 3.125, 1024.0, 0x1p16}) {
                const std::array x{v, below, above, v, below, above, 0x1p-512, 0x1p512, -v};
                const std::array y{e, e, e, -e, -e, -e, e, -e, e};
                std::array<f64, 9> out{};
                kernels->pow_f64(x.data(), y.data(), out.data(), out.size());
                for (usize i = 0; i < out.size(); ++i) {
                    REQUIRE(std::bit_cast<u64>(out[i]) == std::bit_cast<u64>(math::pow(x[i], y[i])));
                }
            }
        }
    }
}

TEST_CASE("batch_pairs_match_scalar_bit_for_bit_on_ten_million_inputs_per_tier") {
    for (const auto& p : pairs) {
        sweep_pair<f32>(p, 0x9a12u + static_cast<u32>(p.name[1]));
        sweep_pair<f64>(p, 0x9a16u + static_cast<u32>(p.name[2]));
    }
}

// Covers every tail and both in-place forms: out as the first and as the second input.
template <class Float>
void check_pair_lengths(const Pair& p) {
    using Bits = typename Traits<Float>::Bits;
    constexpr std::array<usize, 6> lengths{0, 1, 7, 15, 17, 1023};
    constexpr usize guard = 4;
    const Float sentinel = std::bit_cast<Float>(static_cast<Bits>(0x5a5a5a5a5a5a5a5aull));
    test::MathRandom random(0x7a117u);
    const auto scalar = PairTraits<Float>::scalar(p);
    const auto& edges = Traits<Float>::edges;
    for (const auto* kernels : tiers_under_test()) {
        const auto batch = kernels->*PairTraits<Float>::member(p);
        for (const usize length : lengths) {
            std::vector<Float> a(length), b(length);
            for (usize i = 0; i < length; ++i) {
                a[i] = i % 5 == 3 ? std::bit_cast<Float>(edges[i % edges.size()])
                                  : random_value<Float>(random, p.first);
                b[i] = i % 7 == 2 ? std::bit_cast<Float>(edges[(i / 7) % edges.size()])
                                  : second_value<Float>(random, p);
            }
            std::vector<Float> out(length + guard, sentinel);
            batch(a.data(), b.data(), out.data(), length);
            std::vector<Float> over_a(a), over_b(b);
            over_a.resize(length + guard, sentinel);
            over_b.resize(length + guard, sentinel);
            batch(over_a.data(), b.data(), over_a.data(), length);
            batch(a.data(), over_b.data(), over_b.data(), length);
            CAPTURE(std::string(p.name));
            CAPTURE(length);
            CAPTURE(static_cast<int>(kernels->tier));
            for (usize i = 0; i < length; ++i) {
                const Bits expected = std::bit_cast<Bits>(scalar(a[i], b[i]));
                CHECK(std::bit_cast<Bits>(out[i]) == expected);
                CHECK(std::bit_cast<Bits>(over_a[i]) == expected);
                CHECK(std::bit_cast<Bits>(over_b[i]) == expected);
            }
            for (usize i = length; i < length + guard; ++i) {
                CHECK(std::bit_cast<Bits>(out[i]) == std::bit_cast<Bits>(sentinel));
                CHECK(std::bit_cast<Bits>(over_a[i]) == std::bit_cast<Bits>(sentinel));
                CHECK(std::bit_cast<Bits>(over_b[i]) == std::bit_cast<Bits>(sentinel));
            }
        }
    }
}

template <class Float>
void check_pair_api(const Pair& p) {
    using Bits = typename Traits<Float>::Bits;
    test::MathRandom random(0xa92u);
    std::vector<Float> a(333), b(333), out(333);
    for (usize i = 0; i < a.size(); ++i) {
        a[i] = random_value<Float>(random, p.first);
        b[i] = second_value<Float>(random, p);
    }
    PairTraits<Float>::api(p)(a, b, out);
    const auto scalar = PairTraits<Float>::scalar(p);
    for (usize i = 0; i < a.size(); ++i) {
        CAPTURE(std::string(p.name));
        CHECK(std::bit_cast<Bits>(out[i]) == std::bit_cast<Bits>(scalar(a[i], b[i])));
    }
}

TEST_CASE("batch_pairs_handle_every_tail_length_and_in_place_use") {
    for (const auto& p : pairs) {
        check_pair_lengths<f32>(p);
        check_pair_lengths<f64>(p);
        check_pair_api<f32>(p);
        check_pair_api<f64>(p);
    }
}

#if defined(HX_POSIX)
TEST_CASE("batch_rejects_mismatched_lengths_and_partial_overlap") {
    CHECK(test::child_rejects([] {
        std::array<f32, 4> in{}, out{};
        math::sin(std::span<const f32>(in), std::span<f32>(out).first(3));
    }));
    CHECK(test::child_rejects([] {
        std::array<f64, 8> data{};
        math::exp(std::span<const f64>(data).first(4), std::span<f64>(data).subspan(2, 4));
    }));
    CHECK(!test::child_rejects([] {
        std::array<f64, 8> data{};
        math::exp(std::span<const f64>(data).first(4), std::span<f64>(data).subspan(4, 4));
        math::log(std::span<const f64>(data), std::span<f64>(data));
    }));
    CHECK(test::child_rejects([] {
        std::array<f32, 8> data{};
        math::atan2(std::span<const f32>(data).first(4), std::span<const f32>(data).subspan(4, 4),
                    std::span<f32>(data).subspan(1, 4));
    }));
}
#endif

}
