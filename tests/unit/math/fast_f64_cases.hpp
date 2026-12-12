#pragma once

#include "cogitar/math/fast_transcendental.hpp"
#include "cogitar/math/pow_batch.hpp"
#include "cogitar/math/transcendental.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <span>
#include <vector>

namespace hx::test::fast_f64 {

enum class Kind : u8 { sin, cos, tan, asin, acos, atan, exp, log, atan2, pow };

template <class Scalar, class Batch>
struct Function {
    Kind kind;
    const char* name;
    Scalar oracle, approximation;
    Batch ordinary_batch, fast_batch;
    f64 low, high, rhs_low = 0, rhs_high = 0;
};

using Input = std::span<const f64>;
using Output = std::span<f64>;
using Unary = Function<f64 (*)(f64), void (*)(Input, Output)>;
using Binary = Function<f64 (*)(f64, f64), void (*)(Input, Input, Output)>;

constexpr f64 exp_high = 0x1.62e42fefa39efp+9;

#define HX_FAST_CASE(F, fn, ...) \
    F{Kind::fn, #fn, math::fn, math::fast::fn, math::fn, math::fast::fn, __VA_ARGS__}
inline constexpr std::array unary{
    HX_FAST_CASE(Unary, sin, -32, 32), HX_FAST_CASE(Unary, cos, -32, 32),
    HX_FAST_CASE(Unary, tan, -32, 32), HX_FAST_CASE(Unary, asin, -1, 1),
    HX_FAST_CASE(Unary, acos, -1, 1), HX_FAST_CASE(Unary, atan, -20, 20),
    HX_FAST_CASE(Unary, exp, -708, exp_high), HX_FAST_CASE(Unary, log, 0.001, 1e6),
};
inline constexpr std::array binary{
    HX_FAST_CASE(Binary, atan2, -10, 10, -10, 10),
    HX_FAST_CASE(Binary, pow, 0.5, 2, -1, 1),
};
#undef HX_FAST_CASE

constexpr u64 sign_bit = u64{1} << 63;
constexpr f64 inf = std::numeric_limits<f64>::infinity();
constexpr f64 normal_min = std::numeric_limits<f64>::min();
constexpr f64 max = std::numeric_limits<f64>::max();
constexpr u64 bits(f64 x) { return std::bit_cast<u64>(x); }

inline u64 ulps(f64 a, f64 b) {
    const auto ordered = [](u64 word) { return word & sign_bit ? ~word : word | sign_bit; };
    if (!std::isfinite(a) || !std::isfinite(b)) return std::numeric_limits<u64>::max();
    const u64 x = ordered(bits(a)), y = ordered(bits(b));
    return x > y ? x - y : y - x;
}

constexpr u64 mix(u64 x) {
    // Invertible shifts and odd multipliers decorrelate the two binary axes.
    x = (x ^ (x >> 32)) * 0xd6e8feb86659fd93ULL;
    x = (x ^ (x >> 32)) * 0xd6e8feb86659fd93ULL;
    return x ^ (x >> 32);
}

inline f64 uniform(f64 low, f64 high, u64 index) {
    return low + (high - low) * (static_cast<f64>(mix(index) >> 11) * 0x1p-53);
}

inline std::vector<f64> samples(usize count, f64 low, f64 high, u64 seed) {
    std::vector<f64> result(count);
    for (usize i = 0; i < count; ++i) result[i] = uniform(low, high, seed + i);
    return result;
}

inline f64 binade(f64 low, f64 high, u64 index, u64 word) {
    constexpr u64 mask = (u64{1} << 52) - 1;
    const u64 first = bits(low), last = bits(high);
    const u64 exponent = (first >> 52) + index % ((last >> 52) - (first >> 52) + 1);
    const u64 base = exponent << 52;
    const u64 begin = base < first ? first - base : 0;
    const u64 end = (base | mask) > last ? last - base : mask;
    const u64 offset = begin == 0 && end == mask ? word & mask :
        static_cast<u64>(static_cast<f64>(end - begin + 1) *
                         (static_cast<f64>(word >> 12) * 0x1p-52));
    return std::bit_cast<f64>(base + begin + offset);
}

constexpr bool trig(Kind kind) {
    return kind == Kind::sin || kind == Kind::cos || kind == Kind::tan;
}

inline bool in_domain(Kind kind, f64 a, f64 b = 0) {
    if (trig(kind)) return std::abs(a) <= 32;
    switch (kind) {
    case Kind::asin:
    case Kind::acos: return std::abs(a) <= 1;
    case Kind::atan: return std::isfinite(a);
    case Kind::exp: return a >= -708 && a <= exp_high;
    case Kind::log: return a > 0 && std::isnormal(a);
    case Kind::atan2: return std::isnormal(a) && std::isnormal(b);
    case Kind::pow: return a >= 0.5 && a <= 2 && std::abs(b) <= 1;
    default: return false;
    }
}

inline f64 stratified(const Unary& fn, u64 index) {
    if (index & 1) return uniform(fn.low, fn.high, index);
    const u64 stratum = index >> 2;
    const u64 word = mix(index);
    const bool negative = (index & 2) != 0;
    if (fn.kind == Kind::log) return binade(normal_min, max, index >> 1, word);
    const f64 limit = fn.kind == Kind::atan ? max : negative ? -fn.low : fn.high;
    const f64 value = binade(0, limit, stratum, word);
    return negative ? -value : value;
}

inline std::array<f64, 2> stratified(const Binary& fn, u64 index) {
    const u64 stratum = index >> 2, word = mix(index), other = mix(word);
    if (fn.kind == Kind::pow) {
        const f64 x = binade(0.5, 2, stratum, word);
        const f64 y = index & 1 ? uniform(-1, 1, other) :
            std::copysign(binade(0, 1, stratum, other), index & 2 ? -1.0 : 1.0);
        return {x, y};
    }
    const f64 y = binade(normal_min, max, stratum, word);
    // A full 2046² cycle visits each pair of normal exponent fields in each quadrant.
    const f64 x = binade(normal_min, max, 5 * stratum + stratum / 2046, other);
    return {index & 1 ? -y : y, index & 2 ? -x : x};
}

template <class Emit>
void neighbours(f64 centre, Emit emit) {
    f64 below = centre, above = centre;
    emit(centre);
    for (int i = 0; i < 4096; ++i) {
        below = std::nextafter(below, -inf);
        above = std::nextafter(above, inf);
        emit(below);
        emit(above);
    }
}

template <class Emit>
void hard_cases(const Unary& fn, Emit emit) {
    const auto around = [&](f64 centre) {
        neighbours(centre, [&](f64 x) { if (in_domain(fn.kind, x)) emit(x); });
    };
    around(-0.0);
    around(0.0);
    if (trig(fn.kind)) {
        for (int q = -40; q <= 40; ++q) around(q * 0x1.921fb54442d18p-1);
        if (fn.kind == Kind::tan) around(-0x1.dd9418c43331cp+3);
    }
    if (fn.kind == Kind::log) {
        for (const f64 x : {normal_min, 0x1.6a09e667f3bcdp-1, 1.0, 0x1.6a09e667f3bcdp0, max}) {
            around(x);
        }
    } else {
        for (const f64 x : {fn.low, fn.high, -1.0, -0.5, 0.5, 1.0}) around(x);
        if (fn.kind == Kind::atan) {
            around(-max);
            around(max);
            around(-2);
            around(2);
        }
        if (fn.kind == Kind::exp) {
            for (const int q : {-1021, -1000, -1, 0, 1, 1000, 1023}) {
                around((q + 0.5) * 0x1.62e42fefa39efp-1);
            }
        }
    }
}

template <class Emit>
void hard_cases(const Binary& fn, Emit emit) {
    if (fn.kind == Kind::pow) {
        for (const f64 centre : {0.5, 1.0, 2.0}) {
            neighbours(centre, [&](f64 x) {
                for (int i = -16; i <= 16; ++i) {
                    const f64 y = i * 0x1p-4;
                    if (in_domain(fn.kind, x, y)) emit(x, y);
                }
            });
        }
    } else {
        for (const f64 x : {normal_min, 0x1p-500, 1.0, 0x1p500, 0x1p1023}) {
            for (const f64 centre : {x, 0.5 * x, 0x1p-52 * x, normal_min,
                                      x * 0x1p-1022, x * 0x1p-1074}) {
                neighbours(centre, [&](f64 y) {
                    if (!in_domain(fn.kind, y, x)) return;
                    for (const f64 a : {-y, y}) {
                        for (const f64 b : {-x, x}) emit(a, b);
                    }
                });
            }
        }
    }
}

}
