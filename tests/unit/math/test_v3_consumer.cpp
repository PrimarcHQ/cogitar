#include "cogitar/math/fast_transcendental.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/quatd.hpp"
#include "cogitar/math/transcendental.hpp"
#include "sample_random.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#if !defined(__AVX2__)
#error "cogitar_v3_consumer must be built with AVX2 enabled (-march=x86-64-v3 or /arch:AVX2)."
#endif

namespace {

using namespace hx;
using namespace hx::math;

template <class T>
bool same_bits(const T& a, const T& b) {
    using Bytes = std::array<u8, sizeof(T)>;
    return std::bit_cast<Bytes>(a) == std::bit_cast<Bytes>(b);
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

Mat4x4d random_mat4d(test::MathRandom& rng) {
    Mat4x4d m{};
    for (usize c = 0; c < 4; ++c) {
        m.columns[c] = {
            static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0,
            static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0,
            static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0,
            static_cast<f64>(rng.next_f32_unit()) * 2.0 - 1.0,
        };
    }
    m.columns[0].x += 4.0;
    m.columns[1].y += 4.0;
    m.columns[2].z += 4.0;
    m.columns[3].w += 4.0;
    return m;
}

}

int main() {
    test::MathRandom rng(0xc0917a7u);
    u32 failures = 0;

    // 1. AVX2 inline Mat4x4d::inverse vs out-of-line detail::inverse_f64_unfused
    for (int i = 0; i < 4096; ++i) {
        const Mat4x4d m = random_mat4d(rng);
        if (!same_bits(inverse(m), detail::inverse_f64_unfused(m))) {
            ++failures;
        }
    }

    // 2. AVX2 inline Quatd::slerp vs out-of-line detail::slerp_f64_fallback
    for (int i = 0; i < 8192; ++i) {
        const Quatd a = random_unit_quatd(rng);
        const Quatd b = (i % 16 == 0) ? a : (i % 16 == 1 ? Quatd{-a.x, -a.y, -a.z, -a.w}
                                                          : random_unit_quatd(rng));
        const f64 t = (i % 32 == 0) ? 0.0 : (i % 32 == 1 ? 1.0 : static_cast<f64>(rng.next_f32_unit()));
        if (!same_bits(slerp(a, b, t), detail::slerp_f64_fallback(a, b, t))) {
            ++failures;
        }
    }

    // 3. Inline Mat4x4::inverse & strict/fast transcendental smoke under -march=x86-64-v3
    for (int i = 0; i < 2048; ++i) {
        Mat4x4 m{};
        for (Vec4& col : m.columns) {
            col = {rng.next_f32_unit() * 2.0f - 1.0f, rng.next_f32_unit() * 2.0f - 1.0f,
                   rng.next_f32_unit() * 2.0f - 1.0f, rng.next_f32_unit() * 2.0f - 1.0f};
        }
        m.columns[0].x += 4.0f;
        m.columns[1].y += 4.0f;
        m.columns[2].z += 4.0f;
        m.columns[3].w += 4.0f;
        if (!same_bits(inverse(m), detail::inverse_f32_unfused(m))) {
            ++failures;
        }
        const f32 x = rng.next_f32_unit() * 16.0f - 8.0f;
        const f32 p = rng.next_f32_unit() * 8.0f + 0.01f;
        const f32 u = rng.next_f32_unit() * 2.0f - 1.0f;
        failures += std::bit_cast<u32>(math::exp(x)) != std::bit_cast<u32>(strict_fallback::exp(x));
        failures += std::bit_cast<u32>(math::log(p)) != std::bit_cast<u32>(strict_fallback::log(p));
        failures += std::bit_cast<u32>(math::asin(u)) != std::bit_cast<u32>(strict_fallback::asin(u));
        failures += std::bit_cast<u32>(math::acos(u)) != std::bit_cast<u32>(strict_fallback::acos(u));
        failures += std::bit_cast<u32>(math::atan(x)) != std::bit_cast<u32>(strict_fallback::atan(x));
        failures += std::bit_cast<u32>(math::atan2(x, p)) !=
                    std::bit_cast<u32>(strict_fallback::atan2(x, p));
        failures += std::bit_cast<u32>(math::pow(p, u)) !=
                    std::bit_cast<u32>(strict_fallback::pow(p, u));
        const f64 xd = static_cast<f64>(x);
        const f64 pd = static_cast<f64>(p);
        failures += std::bit_cast<u64>(math::exp(xd)) != std::bit_cast<u64>(strict_fallback::exp(xd));
        failures += std::bit_cast<u64>(math::log(pd)) != std::bit_cast<u64>(strict_fallback::log(pd));
        const f32 ft = fast::tan(x);
        const f64 ftd = fast::tan(xd);
        failures += !std::isfinite(ft) || !std::isfinite(ftd);
    }

    std::printf("v3_consumer failures: %u\n", failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
