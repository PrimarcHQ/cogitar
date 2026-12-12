#pragma once

#include "cogitar/base/types.hpp"
#include "cogitar/math/transcendental.hpp"

#include <array>
#include <bit>
#include <limits>

// One template serves the scalar pow and its batch form, so the two cannot drift apart: every
// lane runs the same IEEE operations in the same order. With Clang (clang-cl too) the lanes are a
// vector, lowered to NEON on arm64 and SSE2 on x86-64. GCC and MSVC have no ext_vector_type, so
// there each lane calls the scalar pow, which is the same template instantiated over f64. The
// kernel uses only +, -, *, / and bit moves, never fma or a libm call: fma is a software call on
// x86-64 without FMA, and Dekker's exact product gives the same head and tail inside the range
// the kernel is called on.

// A build may set this to 0 to run the GCC and MSVC lane path under Clang.
#if !defined(HX_POW_VECTOR_LANES)
#if defined(__clang__)
#define HX_POW_VECTOR_LANES 1
#else
#define HX_POW_VECTOR_LANES 0
#endif
#endif

namespace hx::math::pow_detail {

#if HX_POW_VECTOR_LANES
// The lane count is the vector type's: a wider dispatch path instantiates the same kernel over
// f64xN<4> or f64xN<8> and changes nothing here.
template <usize N>
using f64xN = f64 __attribute__((ext_vector_type(N)));
template <usize N>
using i64xN = i64 __attribute__((ext_vector_type(N)));
template <usize N>
using f32xN = f32 __attribute__((ext_vector_type(N)));

template <class V>
struct Lanes {
    static constexpr usize count = sizeof(V) / sizeof(f64);
    static_assert(count >= 2 && (count & (count - 1)) == 0);
    using Int = i64xN<count>;
};
#else
template <class T, usize N>
struct LaneArray {
    std::array<T, N> lanes{};

    [[nodiscard]] T& operator[](usize index) noexcept {
        return lanes[index];
    }

    [[nodiscard]] const T& operator[](usize index) const noexcept {
        return lanes[index];
    }
};

template <usize N>
using f64xN = LaneArray<f64, N>;
template <usize N>
using f32xN = LaneArray<f32, N>;

template <class V>
struct Lanes;
#endif

template <>
struct Lanes<f64> {
    static constexpr usize count = 1;
    using Int = i64;
};

template <class V>
using Int = typename Lanes<V>::Int;

template <class V>
[[nodiscard]] inline Int<V> bits_of(V value) noexcept {
    return std::bit_cast<Int<V>>(value);
}

template <class V>
[[nodiscard]] inline V value_of(Int<V> bits) noexcept {
    return std::bit_cast<V>(bits);
}

// A scalar comparison gives bool and a vector one gives all-ones or zero per lane; both become an
// all-ones or zero word here.
[[nodiscard]] inline i64 lane_mask(bool is_set) noexcept {
    return is_set ? i64{-1} : i64{0};
}

[[nodiscard]] inline i64 lane_mask(i64 mask) noexcept {
    return mask;
}

#if HX_POW_VECTOR_LANES
template <class Mask>
[[nodiscard]] inline auto lane_mask(Mask mask) noexcept {
    return __builtin_convertvector(mask, i64xN<sizeof(Mask) / sizeof(i64)>);
}
#endif

template <class V, class Mask>
[[nodiscard]] inline V select(Mask mask, V when_set, V otherwise) noexcept {
    const Int<V> m = lane_mask(mask);
    return value_of<V>((bits_of(when_set) & m) | (bits_of(otherwise) & ~m));
}

template <class V, class Mask>
[[nodiscard]] inline Int<V> select_int(Mask mask, Int<V> when_set, Int<V> otherwise) noexcept {
    const Int<V> m = lane_mask(mask);
    return (when_set & m) | (otherwise & ~m);
}

template <class V>
struct DoubleDouble {
    V hi;
    V lo;
};

// Knuth's six-operation sum is exact for any finite a and b.
template <class V>
[[nodiscard]] inline DoubleDouble<V> two_sum(V a, V b) noexcept {
    const V s = a + b;
    const V bb = s - a;
    const V e = (a - (s - bb)) + (b - bb);
    return {s, e};
}

// Dekker's three-operation sum is exact when |a| >= |b| or a == 0.
template <class V>
[[nodiscard]] inline DoubleDouble<V> fast_two_sum(V a, V b) noexcept {
    const V s = a + b;
    const V e = b - (s - a);
    return {s, e};
}

// Veltkamp's split at 2^27 + 1 leaves two 26-bit halves, so each partial product is exact and the
// tail equals fma(a, b, -a * b) while |a| and |b| stay below 2^996 and no partial product
// underflows. A tiny factor, such as a y near 2^-1000, breaks the second condition and the tail
// loses bits; the kernel's results do not change, because such a product only feeds an e^t with t
// far below one ulp of 1.
inline constexpr f64 split_factor = 134217729.0;

template <class V>
[[nodiscard]] constexpr DoubleDouble<V> split(V a) noexcept {
    const V c = split_factor * a;
    const V hi = c - (c - a);
    return {hi, a - hi};
}

template <class V>
[[nodiscard]] constexpr DoubleDouble<V> two_prod(V a, V b) noexcept {
    const V p = a * b;
    const DoubleDouble<V> as = split(a);
    const DoubleDouble<V> bs = split(b);
    const V e = ((as.hi * bs.hi - p) + as.hi * bs.lo + as.lo * bs.hi) + as.lo * bs.lo;
    return {p, e};
}

// In these constants, ln 2 comes from 2 atanh(1/3) at 400 bits. ln2_hi keeps 42 bits so that
// k * ln2_hi is exact for every exponent k of a finite double; the thresholds are 1024 ln 2 and
// -1075 ln 2.
inline constexpr f64 ln2_hi = 0x1.62e42fefa38p-1;
inline constexpr f64 ln2_lo = 0x1.ef35793c7673p-45;
inline constexpr f64 inv_ln2 = 0x1.71547652b82fep+0;
inline constexpr f64 sqrt_half = 0x1.6a09e667f3bcdp-1;
inline constexpr f64 exp_overflow_x = 0x1.62e42fefa39efp+9;
inline constexpr f64 exp_underflow_x = -0x1.74910d52d3052p+9;

// pow's t carries a tail, so a head at or just below exp_underflow_x can still round up to the
// smallest subnormal; one unit lower leaves those to exp_core, whose scaling rounds them.
inline constexpr f64 pow_underflow_t = exp_underflow_x - 1.0;

// Past this |y ln x| the result is inf or 0 by sign alone, and the exact product's split could
// overflow, so the kernel never forms that product.
inline constexpr f64 pow_product_abs_max = 2048.0;

// Adding 1.5 * 2^52 rounds to an integer in the low mantissa bits under round-to-nearest-even,
// which is rint for |v| < 2^51, and leaves that integer readable from the bits.
inline constexpr f64 round_shifter = 0x1.8p52;

inline constexpr i64 exponent_bias = 1023;
inline constexpr i64 mantissa_bits = 52;
inline constexpr i64 mantissa_mask = (i64{1} << mantissa_bits) - 1;
inline constexpr i64 subnormal_scale_exponent = 54;
inline constexpr f64 subnormal_scale = 0x1p54;
inline constexpr f64 normal_min = 0x1p-1022;

// e^r - 1 - r - r^2 / 2 = r^3 (1/3! + r/4! + ...), with 1/n! for n = 3..13: |r| stays within
// ln 2 / 2 plus rounding, and the first omitted term, 0.347^14 / 14! = 4.2e-18, is below 2^-57.
// Each is one correctly rounded division of exact integers below 2^53.
inline constexpr usize exp_cubic_coefficient_count = 11;

[[nodiscard]] consteval std::array<f64, exp_cubic_coefficient_count> make_exp_coefficients() {
    std::array<f64, exp_cubic_coefficient_count> coefficients{};
    u64 factorial = 2;
    for (u64 n = 3; n <= exp_cubic_coefficient_count + 2; ++n) {
        factorial *= n;
        coefficients[n - 3] = 1.0 / static_cast<f64>(factorial);
    }
    return coefficients;
}

inline constexpr std::array<f64, exp_cubic_coefficient_count> exp_cubic_coefficients =
    make_exp_coefficients();

// atanh(s) = s + s^3 P(z), z = s^2, P(z) = sum over n >= 1 of z^(n-1) / (2n + 1). The terms 1/3 to
// 1/9 run in double-double, because each Horner level passes its error on scaled by only about
// z c(n+1) / c(n) < 0.025, so a double there would cap ln x at about 2^-64 relative; from 1/11
// on a double suffices. With |s| <= 0.1716, z <= 0.0295, the last kept term is 1/33 and the first
// omitted, z^16 / 35, is below 2^-85 relative, so ln x carries about 2^-82 relative.
inline constexpr usize log_tail_coefficient_count = 12;

[[nodiscard]] consteval std::array<f64, log_tail_coefficient_count> make_log_coefficients() {
    std::array<f64, log_tail_coefficient_count> coefficients{};
    for (usize index = 0; index < log_tail_coefficient_count; ++index) {
        coefficients[index] = 1.0 / static_cast<f64>(2 * index + 11);
    }
    return coefficients;
}

inline constexpr std::array<f64, log_tail_coefficient_count> log_tail_coefficients =
    make_log_coefficients();

// Returns 1/k as a head and tail: k head lies within one unit of 1, so 1 - k head is exact.
[[nodiscard]] consteval DoubleDouble<f64> reciprocal_dd(f64 k) {
    const f64 head = 1.0 / k;
    const DoubleDouble<f64> product = two_prod(k, head);
    return {head, ((1.0 - product.hi) - product.lo) / k};
}

inline constexpr std::array<DoubleDouble<f64>, 4> log_head_coefficients = {
    reciprocal_dd(3.0), reciprocal_dd(5.0), reciprocal_dd(7.0), reciprocal_dd(9.0)};

template <class V>
[[nodiscard]] inline DoubleDouble<V> dd_add(DoubleDouble<V> a, DoubleDouble<V> b) noexcept {
    DoubleDouble<V> sum = two_sum(a.hi, b.hi);
    sum.lo = sum.lo + (a.lo + b.lo);
    return fast_two_sum(sum.hi, sum.lo);
}

template <class V>
[[nodiscard]] inline DoubleDouble<V> dd_mul(DoubleDouble<V> a, DoubleDouble<V> b) noexcept {
    DoubleDouble<V> product = two_prod(a.hi, b.hi);
    product.lo = product.lo + (a.hi * b.lo + a.lo * b.hi);
    return fast_two_sum(product.hi, product.lo);
}

template <class V>
[[nodiscard]] inline DoubleDouble<V> dd_constant(DoubleDouble<f64> c) noexcept {
    return {V{} + c.hi, V{} + c.lo};
}

// Takes coefficients in ascending degree. The evaluation order is part of the bit-identical
// contract, so no caller may reassociate it.
template <class V, usize Count>
[[nodiscard]] inline V horner(const std::array<f64, Count>& coefficients, V z) noexcept {
    static_assert(Count >= 1);
    V sum = V{} + coefficients[Count - 1];
    for (usize index = Count - 1; index > 0; --index) {
        sum = sum * z + coefficients[index - 1];
    }
    return sum;
}

// Returns a small integer as a double through the shifter, exactly, with no integer conversion.
template <class V>
[[nodiscard]] inline V small_int_to_double(Int<V> value) noexcept {
    return value_of<V>(bits_of<V>(V{} + round_shifter) + value) - round_shifter;
}

// Returns 2^n for n in [-1022, 1023].
template <class V>
[[nodiscard]] inline V power_of_two(Int<V> n) noexcept {
    return value_of<V>((n + exponent_bias) << mantissa_bits);
}

template <class V>
struct LogArgument {
    V f; // m - 1, exact by Sterbenz, with m = 1 + f in [sqrt(1/2), sqrt(2))
    V e;
};

// Splits a positive finite x as frexp would, then moves m below sqrt(2).
template <class V>
[[nodiscard]] inline LogArgument<V> reduce_log(V x) noexcept {
    const Int<V> zero{};
    const auto is_subnormal = x < normal_min;
    const V scaled = select(is_subnormal, x * subnormal_scale, x);
    const Int<V> bits = bits_of(scaled);
    Int<V> e = ((bits >> mantissa_bits) & 0x7ff) - (exponent_bias - 1);
    e = e - select_int<V>(is_subnormal, zero + subnormal_scale_exponent, zero);
    V m = value_of<V>((bits & mantissa_mask) | ((exponent_bias - 1) << mantissa_bits));
    const auto is_low = m < sqrt_half;
    m = select(is_low, m * 2.0, m);
    e = e - select_int<V>(is_low, zero + 1, zero);
    return {m - 1.0, small_int_to_double<V>(e)};
}

// Returns ln x to about 2^-82 relative. pow's error is |y ln x| times the relative error of ln x,
// up to 745 times, and a ln x near 2^-64 relative was enough to round results across the overflow
// and subnormal edges (review of PR #5).
template <class V>
[[nodiscard]] inline DoubleDouble<V> log_dd(V x) noexcept {
    const LogArgument<V> argument = reduce_log(x);
    const V f = argument.f;
    const V d = 2.0 + f;
    const V d_lo = (2.0 - d) + f;
    const V s_hi = f / d;
    // f - s d is fma(-s, d, f): f - head is exact by Sterbenz, so only the last step rounds.
    const DoubleDouble<V> sd = two_prod(s_hi, d);
    const DoubleDouble<V> s = {s_hi, (((f - sd.hi) - sd.lo) - s_hi * d_lo) / d};
    DoubleDouble<V> z = two_prod(s.hi, s.hi);
    z.lo = z.lo + 2.0 * s.hi * s.lo;
    const V tail = horner(log_tail_coefficients, z.hi);
    DoubleDouble<V> p = two_prod(z.hi, tail);
    p.lo = p.lo + z.lo * tail;
    p = dd_add(dd_constant<V>(log_head_coefficients[3]), fast_two_sum(p.hi, p.lo));
    p = dd_add(dd_constant<V>(log_head_coefficients[2]), dd_mul(z, p));
    p = dd_add(dd_constant<V>(log_head_coefficients[1]), dd_mul(z, p));
    p = dd_add(dd_constant<V>(log_head_coefficients[0]), dd_mul(z, p));
    const DoubleDouble<V> atanh_s = dd_add(s, dd_mul(dd_mul(s, z), p));
    // ln(1 + f) = 2 atanh(s); doubling both parts is exact.
    const V e = argument.e;
    DoubleDouble<V> b = two_sum(e * ln2_hi, 2.0 * atanh_s.hi);
    b.lo = b.lo + (2.0 * atanh_s.lo + e * ln2_lo);
    return fast_two_sum(b.hi, b.lo);
}

// Below this k the scaled tail could underflow, and the result may be subnormal, so the low path
// scales by 2^(k + 1022), which keeps both parts normal and exact, and applies 2^-1022 last.
inline constexpr i64 exp_low_path_k_max = -961;

// Adding 2^52 to a value in [0, 2^52) rounds it to an integer, ties to even.
inline constexpr f64 integer_shifter = 0x1p52;

// Returns e^r as head plus tail, the tail far below the head's last bit. 1 + r, r^2 / 2 and the
// head sums are exact, so the error is the cubic term's own rounding, about 2^-59 absolute.
template <class V>
[[nodiscard]] inline DoubleDouble<V> exp_reduced(DoubleDouble<V> r) noexcept {
    const DoubleDouble<V> one_plus_r = fast_two_sum(V{} + 1.0, r.hi);
    const DoubleDouble<V> r2 = two_prod(r.hi, r.hi);
    const V cubic = r2.hi * r.hi * horner(exp_cubic_coefficients, r.hi);
    DoubleDouble<V> head = two_sum(one_plus_r.hi, 0.5 * r2.hi);
    const DoubleDouble<V> with_cubic = two_sum(head.hi, cubic);
    // r.lo enters scaled by the derivative of e^r at r.hi, close to 1 + r + r^2 / 2.
    const V tail = head.lo + with_cubic.lo +
                   (one_plus_r.lo + 0.5 * r2.lo + r.lo * (one_plus_r.hi + 0.5 * r2.hi));
    head = fast_two_sum(with_cubic.hi, tail);
    return head;
}

// Requires t_hi in [pow_underflow_t, exp_overflow_x]. The result rounds once, from e^r carried as
// head plus tail: rounding e^r to a double before the 2^k scale would round in the wrong binade at
// the overflow edge, and twice for a subnormal result. The head and tail are scaled exactly and
// summed in one rounding. A subnormal result is rounded as an integer count of 2^-1074, with the
// tail's sign deciding a tie the head alone would make.
template <class V>
[[nodiscard]] inline V exp_core(V t_hi, V t_lo) noexcept {
    const V shifted = t_hi * inv_ln2 + round_shifter;
    const V k = shifted - round_shifter;
    const Int<V> k_int = bits_of(shifted) - bits_of<V>(V{} + round_shifter);
    // t_hi - k ln2_hi is exact: k ln2_hi is exact (42 bits times |k| < 2^11) and lies within a
    // factor of 2 of t_hi, so Sterbenz applies; the two-sum keeps the rest of r to about 2^-100.
    const V reduced = t_hi - k * ln2_hi;
    const DoubleDouble<V> e_r = exp_reduced(two_sum(reduced, t_lo - k * ln2_lo));
    const Int<V> zero{};
    const auto is_low = k_int <= exp_low_path_k_max;
    const auto is_high = k_int > 1023;
    const Int<V> first =
        select_int<V>(is_low, k_int + 1022, select_int<V>(is_high, k_int - 1, k_int));
    const Int<V> second =
        select_int<V>(is_low, zero - 1022, select_int<V>(is_high, zero + 1, zero));
    const V scale = power_of_two<V>(first);
    const V normal = (e_r.hi * scale + e_r.lo * scale) * power_of_two<V>(second);
    // On the low path the value times 2^1074 is a count of subnormal units; scaling by 2^52 more
    // is exact, as both parts stay normal there.
    const V units_scale = scale * 0x1p52;
    const DoubleDouble<V> units = two_sum(e_r.hi * units_scale, e_r.lo * units_scale);
    const V nearest = (units.hi + integer_shifter) - integer_shifter;
    const V offset = units.hi - nearest;
    const Int<V> is_tie = lane_mask(offset == 0.5) | lane_mask(offset == -0.5);
    const V rounded = select(is_tie & lane_mask(units.lo > 0.0), units.hi + 0.5,
                             select(is_tie & lane_mask(units.lo < 0.0), units.hi - 0.5, nearest));
    const V subnormal = rounded * 0x1p-52 * normal_min;
    const Int<V> is_subnormal = lane_mask(is_low) & lane_mask(units.hi < integer_shifter);
    return select(is_subnormal, subnormal, normal);
}

#if HX_POW_VECTOR_LANES
// Each lane calls scalar pow so batch and lane helpers stay bit-identical to CORE-MATH.
template <usize N>
[[nodiscard]] inline f64xN<N> pow_lanes(f64xN<N> x, f64xN<N> y) noexcept {
    f64xN<N> result;
    for (usize lane = 0; lane < N; ++lane) result[lane] = math::pow(x[lane], y[lane]);
    return result;
}

template <usize N>
[[nodiscard]] inline f32xN<N> pow_lanes(f32xN<N> x, f32xN<N> y) noexcept {
    f32xN<N> result;
    for (usize lane = 0; lane < N; ++lane) result[lane] = math::pow(x[lane], y[lane]);
    return result;
}
#else
// Each lane is the scalar pow, whose general path is this same kernel instantiated over f64, so
// these lanes equal Clang's vector lanes bit for bit.
template <usize N>
[[nodiscard]] inline f64xN<N> pow_lanes(f64xN<N> x, f64xN<N> y) noexcept {
    f64xN<N> result;
    for (usize lane = 0; lane < N; ++lane) result[lane] = math::pow(x[lane], y[lane]);
    return result;
}

template <usize N>
[[nodiscard]] inline f32xN<N> pow_lanes(f32xN<N> x, f32xN<N> y) noexcept {
    f32xN<N> result;
    for (usize lane = 0; lane < N; ++lane) result[lane] = math::pow(x[lane], y[lane]);
    return result;
}
#endif

}
