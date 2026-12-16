#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/quatd.hpp"
#include "cogitar/math/transcendental.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <charconv>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>

namespace {

using namespace hx;
using namespace hx::math;

constexpr usize worker_count = 6;

template <class T>
bool same_bits(const T& a, const T& b) {
    using Bytes = std::array<u8, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
}

u64 sweep_f32_unary(const char* name, f32 (*inlined)(f32), f32 (*fallback)(f32), u32 stride) {
    std::array<u64, worker_count> fails{};
    std::array<std::jthread, worker_count> workers;
    const u64 total = u64{1} << 32;
    for (usize w = 0; w < worker_count; ++w) {
        workers[w] = std::jthread([&, w] {
            u64 local = 0;
            for (u64 bits = w * stride; bits < total; bits += u64{worker_count} * stride) {
                const f32 x = std::bit_cast<f32>(static_cast<u32>(bits));
                if (std::bit_cast<u32>(inlined(x)) != std::bit_cast<u32>(fallback(x))) {
                    ++local;
                }
            }
            fails[w] = local;
        });
    }
    for (auto& t : workers) t.join();
    u64 sum = 0;
    for (u64 f : fails) sum += f;
    std::printf("inline-vs-fallback f32.%s (stride=%u): %" PRIu64 " mismatches\n", name, stride, sum);
    std::fflush(stdout);
    return sum;
}

Quatd random_unit_quatd(test::MathRandom& rng) {
    for (;;) {
        const f64 x = static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0;
        const f64 y = static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0;
        const f64 z = static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0;
        const f64 w = static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0;
        const f64 n2 = x * x + y * y + z * z + w * w;
        if (n2 > 0.01) {
            const f64 inv = 1.0 / std::sqrt(n2);
            return normalize(Quatd{x * inv, y * inv, z * inv, w * inv});
        }
    }
}

}

int main(int argc, char** argv) {
    // Optional stride argument for unary f32 (1 = exhaustive 2^32, default 16 for ~268M/fn).
    u32 stride = 16;
    u64 pairs = 2'000'000;
    if (argc > 1) {
        u32 parsed = 0;
        const char* s = argv[1];
        const auto [ptr, ec] = std::from_chars(s, s + std::char_traits<char>::length(s), parsed);
        if (ec != std::errc{} || *ptr != '\0' || parsed == 0) return EXIT_FAILURE;
        stride = parsed;
    }
    if (argc > 2) {
        u64 parsed = 0;
        const char* s = argv[2];
        const auto [ptr, ec] = std::from_chars(s, s + std::char_traits<char>::length(s), parsed);
        if (ec != std::errc{} || *ptr != '\0' || parsed == 0) return EXIT_FAILURE;
        pairs = parsed;
    }

    u64 total_fails = 0;
    total_fails += sweep_f32_unary("exp", math::exp, strict_fallback::exp, stride);
    total_fails += sweep_f32_unary("log", math::log, strict_fallback::log, stride);
    total_fails += sweep_f32_unary("asin", math::asin, strict_fallback::asin, stride);
    total_fails += sweep_f32_unary("acos", math::acos, strict_fallback::acos, stride);
    total_fails += sweep_f32_unary("atan", math::atan, strict_fallback::atan, stride);

    test::MathRandom rng(0x51ee9f01u);
    u64 atan2_f = 0, pow_f = 0, exp64_f = 0, log64_f = 0;
    for (u64 i = 0; i < pairs; ++i) {
        const f32 a = std::bit_cast<f32>(rng.next_u32());
        const f32 b = std::bit_cast<f32>(rng.next_u32());
        atan2_f += std::bit_cast<u32>(math::atan2(a, b)) !=
                   std::bit_cast<u32>(strict_fallback::atan2(a, b));
        pow_f += std::bit_cast<u32>(math::pow(a, b)) !=
                 std::bit_cast<u32>(strict_fallback::pow(a, b));
        const f64 x = static_cast<f64>(rng.next_f32_unit()) * 1400.0 - 700.0;
        const f64 p = std::ldexp(1.0 + static_cast<f64>(rng.next_f32_unit()),
                                 static_cast<int>(rng.next_u32() % 2000u) - 1000);
        exp64_f += std::bit_cast<u64>(math::exp(x)) !=
                   std::bit_cast<u64>(strict_fallback::exp(x));
        log64_f += std::bit_cast<u64>(math::log(p)) !=
                   std::bit_cast<u64>(strict_fallback::log(p));
    }
    std::printf("inline-vs-fallback f32.atan2 (%" PRIu64 "): %" PRIu64 " mismatches\n", pairs, atan2_f);
    std::printf("inline-vs-fallback f32.pow   (%" PRIu64 "): %" PRIu64 " mismatches\n", pairs, pow_f);
    std::printf("inline-vs-fallback f64.exp   (%" PRIu64 "): %" PRIu64 " mismatches\n", pairs, exp64_f);
    std::printf("inline-vs-fallback f64.log   (%" PRIu64 "): %" PRIu64 " mismatches\n", pairs, log64_f);
    total_fails += atan2_f + pow_f + exp64_f + log64_f;

    u64 slerp_f = 0, inv32_f = 0, inv64_f = 0;
    const u64 geom_count = std::min<u64>(pairs, 200'000);
    for (u64 i = 0; i < geom_count; ++i) {
        const Quatd qa = random_unit_quatd(rng);
        const Quatd qb = random_unit_quatd(rng);
        const f64 t = static_cast<f64>(rng.next_f32_unit());
        slerp_f += !same_bits(slerp(qa, qb, t), detail::slerp_f64_fallback(qa, qb, t));

        Mat4x4 m32{};
        Mat4x4d m64{};
        for (usize c = 0; c < 4; ++c) {
            m32.columns[c] = {rng.next_f32_unit() * 2.0f - 1.0f, rng.next_f32_unit() * 2.0f - 1.0f,
                              rng.next_f32_unit() * 2.0f - 1.0f, rng.next_f32_unit() * 2.0f - 1.0f};
            m64.columns[c] = {static_cast<f64>(m32.columns[c].x), static_cast<f64>(m32.columns[c].y),
                              static_cast<f64>(m32.columns[c].z), static_cast<f64>(m32.columns[c].w)};
        }
        m32.columns[0].x += 4.0f; m32.columns[1].y += 4.0f;
        m32.columns[2].z += 4.0f; m32.columns[3].w += 4.0f;
        m64.columns[0].x += 4.0; m64.columns[1].y += 4.0;
        m64.columns[2].z += 4.0; m64.columns[3].w += 4.0;
        inv32_f += !same_bits(inverse(m32), detail::inverse_f32_unfused(m32));
        inv64_f += !same_bits(inverse(m64), detail::inverse_f64_unfused(m64));
    }
    std::printf("inline-vs-fallback f64.slerp (%" PRIu64 "): %" PRIu64 " mismatches\n", geom_count, slerp_f);
    std::printf("inline-vs-fallback f32.inv   (%" PRIu64 "): %" PRIu64 " mismatches\n", geom_count, inv32_f);
    std::printf("inline-vs-fallback f64.inv   (%" PRIu64 "): %" PRIu64 " mismatches\n", geom_count, inv64_f);
    total_fails += slerp_f + inv32_f + inv64_f;

    std::printf("TOTAL_MISMATCHES=%" PRIu64 "\n", total_fails);
    return total_fails == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
