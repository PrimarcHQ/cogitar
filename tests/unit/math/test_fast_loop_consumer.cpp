// Built with contraction on and without Cogitar's FP flags, like a consumer's own loops. Each
// kernel is inlined into an array loop, with and without the clamp idiom that lets the compiler
// prove its input is not NaN, and must match the library span bit for bit (the header contract:
// inline and span results are identical).
#include "cogitar/base/compiler.h"
#include "cogitar/math/fast_transcendental.hpp"

#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <vector>

using hx::f32;
using hx::f64;
using hx::u32;
using hx::u64;
using hx::usize;
namespace fast = hx::math::fast;

// extern "C" keeps the loop symbols plain for the vectorisation check on the object file.
extern "C" {
HX_NOINLINE void cogitar_loop_asin_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::asin(in[i]);
}
HX_NOINLINE void cogitar_loop_acos_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::acos(in[i]);
}
HX_NOINLINE void cogitar_loop_atan_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::atan(in[i]);
}
HX_NOINLINE void cogitar_loop_log_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::log(in[i]);
}
HX_NOINLINE void cogitar_clamp_asin_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::asin(std::fmax(std::fmin(in[i], 1.0f), -1.0f));
}
HX_NOINLINE void cogitar_clamp_acos_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::acos(std::fmax(std::fmin(in[i], 1.0f), -1.0f));
}
HX_NOINLINE void cogitar_clamp_atan_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::atan(std::fmax(std::fmin(in[i], 1.0f), -1.0f));
}
HX_NOINLINE void cogitar_clamp_log_f32(const f32* in, f32* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::log(std::fmax(std::fmin(in[i], FLT_MAX), FLT_MIN));
}
HX_NOINLINE void cogitar_loop_asin_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::asin(in[i]);
}
HX_NOINLINE void cogitar_loop_acos_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::acos(in[i]);
}
HX_NOINLINE void cogitar_loop_atan_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::atan(in[i]);
}
HX_NOINLINE void cogitar_clamp_asin_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::asin(std::fmax(std::fmin(in[i], 1.0), -1.0));
}
HX_NOINLINE void cogitar_clamp_acos_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::acos(std::fmax(std::fmin(in[i], 1.0), -1.0));
}
HX_NOINLINE void cogitar_clamp_atan_f64(const f64* in, f64* out, usize n) {
    for (usize i = 0; i < n; ++i) out[i] = fast::atan(std::fmax(std::fmin(in[i], 1.0), -1.0));
}
}

namespace {

constexpr usize chunk = usize{1} << 20;

template <class T>
using Loop = void (*)(const T*, T*, usize);
template <class T>
using Span = void (*)(std::span<const T>, std::span<T>) noexcept;

struct Case32 {
    const char* name;
    Loop<f32> loop;
    Span<f32> span;
    f32 low, high;
    // The header lets scalar log scale positive subnormals inline, while the span delegates
    // them to ordinary log, so those lanes are documented to differ and are skipped.
    bool skip_positive_subnormals = false;
};
struct Case64 {
    const char* name;
    Loop<f64> loop;
    Span<f64> span;
    f64 low, high;
};

u64 mix(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Counts lanes where the inlined loop differs from the span on the (clamped) inputs.
template <class T, class Bits>
u64 compare(Loop<T> loop, Span<T> span, std::vector<T>& in, T low, T high,
            bool skip_positive_subnormals = false) {
    std::vector<T> clamped(in.size()), got(in.size()), want(in.size());
    for (usize i = 0; i < in.size(); ++i) {
        clamped[i] = (low == high) ? in[i] : std::fmax(std::fmin(in[i], high), low);
    }
    loop(in.data(), got.data(), in.size());
    span(std::span<const T>(clamped), std::span<T>(want));
    u64 different = 0;
    for (usize i = 0; i < in.size(); ++i) {
        const Bits x = std::bit_cast<Bits>(in[i]);
        const Bits smallest_normal = std::bit_cast<Bits>(std::numeric_limits<T>::min());
        if (skip_positive_subnormals && x != 0 && x < smallest_normal) {
            continue;
        }
        different += std::bit_cast<Bits>(got[i]) != std::bit_cast<Bits>(want[i]);
    }
    return different;
}

template <class T>
void add_specials(std::vector<T>& v) {
    using L = std::numeric_limits<T>;
    for (T x : {T(0), -T(0), T(1), -T(1), T(0.5), -T(0.5), L::min(), -L::min(), L::denorm_min(),
                -L::denorm_min(), L::max(), -L::max(), L::infinity(), -L::infinity(),
                L::quiet_NaN(), -L::quiet_NaN(), L::signaling_NaN(), std::nextafter(T(1), T(0)),
                std::nextafter(T(1), T(2)), std::nextafter(-T(1), T(0)),
                std::nextafter(-T(1), -T(2))}) {
        v.push_back(x);
    }
}

}

int main() {
    if (fast::batch_kernel_tier() != hx::cpu::KernelTier::scalar) {
        std::fputs("Loop consumer test requires the unfused scalar span tier.\n", stderr);
        return EXIT_FAILURE;
    }
    constexpr f32 none32 = 0;
    const Case32 cases32[] = {
        {"asin", cogitar_loop_asin_f32, fast::asin, none32, none32},
        {"acos", cogitar_loop_acos_f32, fast::acos, none32, none32},
        {"atan", cogitar_loop_atan_f32, fast::atan, none32, none32},
        {"log", cogitar_loop_log_f32, fast::log, none32, none32, true},
        {"clamped asin", cogitar_clamp_asin_f32, fast::asin, -1.0f, 1.0f},
        {"clamped acos", cogitar_clamp_acos_f32, fast::acos, -1.0f, 1.0f},
        {"clamped atan", cogitar_clamp_atan_f32, fast::atan, -1.0f, 1.0f},
        {"clamped log", cogitar_clamp_log_f32, fast::log, FLT_MIN, FLT_MAX},
    };
    const Case64 cases64[] = {
        {"asin", cogitar_loop_asin_f64, fast::asin, 0.0, 0.0},
        {"acos", cogitar_loop_acos_f64, fast::acos, 0.0, 0.0},
        {"atan", cogitar_loop_atan_f64, fast::atan, 0.0, 0.0},
        {"clamped asin", cogitar_clamp_asin_f64, fast::asin, -1.0, 1.0},
        {"clamped acos", cogitar_clamp_acos_f64, fast::acos, -1.0, 1.0},
        {"clamped atan", cogitar_clamp_atan_f64, fast::atan, -1.0, 1.0},
    };
    u64 total = 0;
    std::vector<f32> in32;
    in32.reserve(chunk);
    for (const Case32& c : cases32) {
        u64 different = 0, inputs = 0;
        // Every 97th bit pattern over the whole f32 range, then a dense slice around [-1, 1].
        u64 bits = 0;
        while (bits <= 0xffffffffull) {
            in32.clear();
            for (; bits <= 0xffffffffull && in32.size() < chunk; bits += 97) {
                in32.push_back(std::bit_cast<f32>(static_cast<u32>(bits)));
            }
            inputs += in32.size();
            different += compare<f32, u32>(c.loop, c.span, in32, c.low, c.high,
                                            c.skip_positive_subnormals);
        }
        for (u64 block = 0; block < 4; ++block) {
            in32.clear();
            for (u64 i = 0; i < chunk; ++i) {
                const f64 unit = static_cast<f64>(mix(block * chunk + i) >> 11) * 0x1p-53;
                in32.push_back(static_cast<f32>(-1.25 + 2.5 * unit));
            }
            if (block == 0) add_specials(in32);
            inputs += in32.size();
            different += compare<f32, u32>(c.loop, c.span, in32, c.low, c.high,
                                            c.skip_positive_subnormals);
        }
        std::printf("f32 %-13s %llu/%llu bit mismatches\n", c.name,
                    static_cast<unsigned long long>(different),
                    static_cast<unsigned long long>(inputs));
        total += different;
    }
    std::vector<f64> in64;
    in64.reserve(chunk + 32);
    for (const Case64& c : cases64) {
        u64 different = 0, inputs = 0;
        // Random bit patterns over the whole f64 range, then a dense slice around [-1, 1].
        for (u64 block = 0; block < 24; ++block) {
            in64.clear();
            for (u64 i = 0; i < chunk; ++i) {
                const u64 r = mix((block << 32) + i);
                in64.push_back(block < 8 ? std::bit_cast<f64>(r)
                                         : -1.25 + 2.5 * static_cast<f64>(r >> 11) * 0x1p-53);
            }
            if (block == 0) add_specials(in64);
            inputs += in64.size();
            different += compare<f64, u64>(c.loop, c.span, in64, c.low, c.high);
        }
        std::printf("f64 %-13s %llu/%llu bit mismatches\n", c.name,
                    static_cast<unsigned long long>(different),
                    static_cast<unsigned long long>(inputs));
        total += different;
    }
    std::printf("total: %llu bit mismatches\n", static_cast<unsigned long long>(total));
    return total == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
