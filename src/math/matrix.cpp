#include "cogitar/base/assert.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/mat3.hpp"
#include "cogitar/math/mat4x4.hpp"
#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quat.hpp"
#include "cogitar/math/vec.hpp"
#include "inverse_oracle.hpp"

#include <cmath>

#include <array>
#include <bit>
#include <type_traits>

#if defined(HX_USE_NEON)
#include <arm_neon.h>
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include <immintrin.h>
#if HX_X86_LEVEL >= 3 && defined(HX_COMPILER_CLANG)
#define COGITAR_WIDE_INVERSE
#define COGITAR_INVERSE_TARGET HX_TARGET("avx2")
#endif
#endif

#ifndef COGITAR_INVERSE_TARGET
#define COGITAR_INVERSE_TARGET
#endif

namespace hx::math {

namespace {

template <class F>
struct Minors {
    std::array<F, 6> s;
    std::array<F, 6> c;
};

template <class F>
using Rows = std::array<std::array<F, 4>, 4>;

template <class M>
auto load_rows(const M& m) noexcept {
    Rows<decltype(element(m, 0, 0))> rows{};
    for (u32 row = 0; row < 4; ++row) {
        for (u32 column = 0; column < 4; ++column) {
            rows[row][column] = element(m, row, column);
        }
    }
    return rows;
}

template <class F>
Minors<F> compute_minors(const Rows<F>& e) noexcept {
    Minors<F> k{};
    k.s[0] = e[0][0] * e[1][1] - e[1][0] * e[0][1];
    k.s[1] = e[0][0] * e[1][2] - e[1][0] * e[0][2];
    k.s[2] = e[0][0] * e[1][3] - e[1][0] * e[0][3];
    k.s[3] = e[0][1] * e[1][2] - e[1][1] * e[0][2];
    k.s[4] = e[0][1] * e[1][3] - e[1][1] * e[0][3];
    k.s[5] = e[0][2] * e[1][3] - e[1][2] * e[0][3];
    k.c[0] = e[2][0] * e[3][1] - e[3][0] * e[2][1];
    k.c[1] = e[2][0] * e[3][2] - e[3][0] * e[2][2];
    k.c[2] = e[2][0] * e[3][3] - e[3][0] * e[2][3];
    k.c[3] = e[2][1] * e[3][2] - e[3][1] * e[2][2];
    k.c[4] = e[2][1] * e[3][3] - e[3][1] * e[2][3];
    k.c[5] = e[2][2] * e[3][3] - e[3][2] * e[2][3];
    return k;
}

template <class F>
F determinant_from_minors(const Minors<F>& k) noexcept {
    return k.s[0] * k.c[5] - k.s[1] * k.c[4] + k.s[2] * k.c[3] + k.s[3] * k.c[2] - k.s[4] * k.c[1] +
           k.s[5] * k.c[0];
}

#if defined(COGITAR_WIDE_INVERSE)
// Only the private kernel may assume the configured ISA, not inline header functions.
#pragma clang attribute push(__attribute__((target("avx2"))), apply_to = function)
#endif

// Each step of inverse_with is a lane-wise IEEE operation or a pure lane move, so the scalar
// oracle, SSE2 and NEON round identically and the inverse replays across machines.
template <class V>
V mul(const V& a, const V& b) noexcept {
    return a * b;
}

template <class V>
V add(const V& a, const V& b) noexcept {
    return a + b;
}

template <class V>
V sub(const V& a, const V& b) noexcept {
    return a - b;
}

template <class V>
V low_halves(const V& a, const V& b) noexcept {
    return {.x = a.x, .y = a.y, .z = b.x, .w = b.y};
}

template <class V>
V high_halves(const V& a, const V& b) noexcept {
    return {.x = a.z, .y = a.w, .z = b.z, .w = b.w};
}

template <class V>
V even_lanes(const V& a, const V& b) noexcept {
    return {.x = a.x, .y = a.z, .z = b.x, .w = b.z};
}

template <class V>
V odd_lanes(const V& a, const V& b) noexcept {
    return {.x = a.y, .y = a.w, .z = b.y, .w = b.w};
}

template <class V>
V swap_neighbours(const V& a) noexcept {
    return {.x = a.y, .y = a.x, .z = a.w, .w = a.z};
}

template <class V>
V swap_halves(const V& a) noexcept {
    return {.x = a.z, .y = a.w, .z = a.x, .w = a.y};
}

#if defined(HX_USE_NEON)
using NativeLanes = float32x4_t;

HX_FORCE_INLINE NativeLanes mul(NativeLanes a, NativeLanes b) noexcept {
    return vmulq_f32(a, b);
}

HX_FORCE_INLINE NativeLanes add(NativeLanes a, NativeLanes b) noexcept {
    return vaddq_f32(a, b);
}

HX_FORCE_INLINE NativeLanes sub(NativeLanes a, NativeLanes b) noexcept {
    return vsubq_f32(a, b);
}

HX_FORCE_INLINE NativeLanes low_halves(NativeLanes a, NativeLanes b) noexcept {
    return vcombine_f32(vget_low_f32(a), vget_low_f32(b));
}

HX_FORCE_INLINE NativeLanes high_halves(NativeLanes a, NativeLanes b) noexcept {
    return vcombine_f32(vget_high_f32(a), vget_high_f32(b));
}

HX_FORCE_INLINE NativeLanes even_lanes(NativeLanes a, NativeLanes b) noexcept {
    return vuzp1q_f32(a, b);
}

HX_FORCE_INLINE NativeLanes odd_lanes(NativeLanes a, NativeLanes b) noexcept {
    return vuzp2q_f32(a, b);
}

HX_FORCE_INLINE NativeLanes swap_neighbours(NativeLanes a) noexcept {
    return vrev64q_f32(a);
}

HX_FORCE_INLINE NativeLanes swap_halves(NativeLanes a) noexcept {
    return vextq_f32(a, a, 2);
}

// Keep the cofactor kernel's two halves in whole registers rather than letting
// SLP form pairs across the column boundaries.
struct NativeDoubleLanes {
    float64x2_t low;
    float64x2_t high;
};

HX_FORCE_INLINE NativeDoubleLanes mul(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {vmulq_f64(a.low, b.low), vmulq_f64(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes add(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {vaddq_f64(a.low, b.low), vaddq_f64(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes sub(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {vsubq_f64(a.low, b.low), vsubq_f64(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes low_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {a.low, b.low};
}

HX_FORCE_INLINE NativeDoubleLanes high_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {a.high, b.high};
}

HX_FORCE_INLINE NativeDoubleLanes even_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {vzip1q_f64(a.low, a.high), vzip1q_f64(b.low, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes odd_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {vzip2q_f64(a.low, a.high), vzip2q_f64(b.low, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes swap_neighbours(NativeDoubleLanes a) noexcept {
    return {vextq_f64(a.low, a.low, 1), vextq_f64(a.high, a.high, 1)};
}

HX_FORCE_INLINE NativeDoubleLanes swap_halves(NativeDoubleLanes a) noexcept {
    return {a.high, a.low};
}
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
using NativeLanes = __m128;

HX_FORCE_INLINE NativeLanes mul(NativeLanes a, NativeLanes b) noexcept {
    return _mm_mul_ps(a, b);
}

HX_FORCE_INLINE NativeLanes add(NativeLanes a, NativeLanes b) noexcept {
    return _mm_add_ps(a, b);
}

HX_FORCE_INLINE NativeLanes sub(NativeLanes a, NativeLanes b) noexcept {
    return _mm_sub_ps(a, b);
}

HX_FORCE_INLINE NativeLanes low_halves(NativeLanes a, NativeLanes b) noexcept {
    return _mm_movelh_ps(a, b);
}

HX_FORCE_INLINE NativeLanes high_halves(NativeLanes a, NativeLanes b) noexcept {
    return _mm_movehl_ps(b, a);
}

HX_FORCE_INLINE NativeLanes even_lanes(NativeLanes a, NativeLanes b) noexcept {
    return _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0));
}

HX_FORCE_INLINE NativeLanes odd_lanes(NativeLanes a, NativeLanes b) noexcept {
    return _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1));
}

HX_FORCE_INLINE NativeLanes swap_neighbours(NativeLanes a) noexcept {
    return _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1));
}

HX_FORCE_INLINE NativeLanes swap_halves(NativeLanes a) noexcept {
    return _mm_shuffle_ps(a, a, _MM_SHUFFLE(1, 0, 3, 2));
}

#if defined(COGITAR_WIDE_INVERSE)
// Keep a whole double column together without changing cofactor or reduction order.
struct NativeDoubleLanes {
    __m256d lanes;
};

HX_FORCE_INLINE NativeDoubleLanes mul(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_mul_pd(a.lanes, b.lanes)};
}

HX_FORCE_INLINE NativeDoubleLanes add(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_add_pd(a.lanes, b.lanes)};
}

HX_FORCE_INLINE NativeDoubleLanes sub(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_sub_pd(a.lanes, b.lanes)};
}

HX_FORCE_INLINE NativeDoubleLanes low_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_permute2f128_pd(a.lanes, b.lanes, 0x20)};
}

HX_FORCE_INLINE NativeDoubleLanes high_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_permute2f128_pd(a.lanes, b.lanes, 0x31)};
}

HX_FORCE_INLINE NativeDoubleLanes even_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_permute4x64_pd(_mm256_unpacklo_pd(a.lanes, b.lanes), _MM_SHUFFLE(3, 1, 2, 0))};
}

HX_FORCE_INLINE NativeDoubleLanes odd_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm256_permute4x64_pd(_mm256_unpackhi_pd(a.lanes, b.lanes), _MM_SHUFFLE(3, 1, 2, 0))};
}

HX_FORCE_INLINE NativeDoubleLanes swap_neighbours(NativeDoubleLanes a) noexcept {
    return {_mm256_permute_pd(a.lanes, 5)};
}

HX_FORCE_INLINE NativeDoubleLanes swap_halves(NativeDoubleLanes a) noexcept {
    return {_mm256_permute4x64_pd(a.lanes, _MM_SHUFFLE(1, 0, 3, 2))};
}
#else
// The library builds without auto-vectorisation, so without explicit pairs the f64 cofactor
// kernel runs one lane at a time.
struct NativeDoubleLanes {
    __m128d low;
    __m128d high;
};

HX_FORCE_INLINE NativeDoubleLanes mul(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm_mul_pd(a.low, b.low), _mm_mul_pd(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes add(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm_add_pd(a.low, b.low), _mm_add_pd(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes sub(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm_sub_pd(a.low, b.low), _mm_sub_pd(a.high, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes low_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {a.low, b.low};
}

HX_FORCE_INLINE NativeDoubleLanes high_halves(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {a.high, b.high};
}

HX_FORCE_INLINE NativeDoubleLanes even_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm_unpacklo_pd(a.low, a.high), _mm_unpacklo_pd(b.low, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes odd_lanes(NativeDoubleLanes a, NativeDoubleLanes b) noexcept {
    return {_mm_unpackhi_pd(a.low, a.high), _mm_unpackhi_pd(b.low, b.high)};
}

HX_FORCE_INLINE NativeDoubleLanes swap_neighbours(NativeDoubleLanes a) noexcept {
    return {_mm_shuffle_pd(a.low, a.low, 1), _mm_shuffle_pd(a.high, a.high, 1)};
}

HX_FORCE_INLINE NativeDoubleLanes swap_halves(NativeDoubleLanes a) noexcept {
    return {a.high, a.low};
}
#endif
#else
using NativeLanes = Vec4;
#endif

template <class V>
struct Cofactors {
    V row0;
    V row1;
    V row2;
    V row3;
    std::array<V, 4> minors;
};

// The cofactor order is Intel's SSE inverse (document 245043-001) as Jolt adapts it in
// Mat44::Inversed (Jolt/Math/Mat44.inl:664-818@cf16769bb0ed, MIT); no step fuses.
template <class V>
HX_FORCE_INLINE Cofactors<V> cofactors_of(V c0, V c1, V c2, V c3) noexcept {
    V row0, row1, row2, row3;
#if defined(COGITAR_WIDE_INVERSE)
    if constexpr (std::is_same_v<V, NativeDoubleLanes>) {
        const V ab{_mm256_unpacklo_pd(c0.lanes, c1.lanes)};
        const V cd{_mm256_unpacklo_pd(c2.lanes, c3.lanes)};
        const V ef{_mm256_unpackhi_pd(c0.lanes, c1.lanes)};
        const V gh{_mm256_unpackhi_pd(c2.lanes, c3.lanes)};
        row0 = low_halves(ab, cd);
        row1 = low_halves(gh, ef);
        row2 = high_halves(ab, cd);
        row3 = high_halves(gh, ef);
    } else
#endif
    {
        const V ab = low_halves(c0, c1);
        const V cd = low_halves(c2, c3);
        row0 = even_lanes(ab, cd);
        row1 = odd_lanes(cd, ab);
        const V ef = high_halves(c0, c1);
        const V gh = high_halves(c2, c3);
        row2 = even_lanes(ef, gh);
        row3 = odd_lanes(gh, ef);
    }
    const V original_row2 = row2;

    V tmp = swap_neighbours(mul(row2, row3));
    V minor0 = mul(row1, tmp);
    V minor1 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(mul(row1, tmp), minor0);
    minor1 = swap_halves(sub(mul(row0, tmp), minor1));

    tmp = swap_neighbours(mul(row1, row2));
    minor0 = add(mul(row3, tmp), minor0);
    V minor3 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(minor0, mul(row3, tmp));
    minor3 = swap_halves(sub(mul(row0, tmp), minor3));

    tmp = swap_neighbours(mul(swap_halves(row1), row3));
    row2 = swap_halves(row2);
    minor0 = add(mul(row2, tmp), minor0);
    V minor2 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(minor0, mul(row2, tmp));
    minor2 = swap_halves(sub(mul(row0, tmp), minor2));

    tmp = swap_neighbours(mul(row0, row1));
    minor2 = add(mul(row3, tmp), minor2);
    minor3 = sub(mul(row2, tmp), minor3);
    tmp = swap_halves(tmp);
    minor2 = sub(mul(row3, tmp), minor2);
    minor3 = sub(minor3, mul(row2, tmp));

    tmp = swap_neighbours(mul(row0, row3));
    minor1 = sub(minor1, mul(row2, tmp));
    minor2 = add(mul(row1, tmp), minor2);
    tmp = swap_halves(tmp);
    minor1 = add(mul(row2, tmp), minor1);
    minor2 = sub(minor2, mul(row1, tmp));

    tmp = swap_neighbours(mul(row0, row2));
    minor1 = add(mul(row3, tmp), minor1);
    minor3 = sub(minor3, mul(row1, tmp));
    tmp = swap_halves(tmp);
    minor1 = sub(minor1, mul(row3, tmp));
    minor3 = add(mul(row1, tmp), minor3);
    return {row0, row1, original_row2, row3, {minor0, minor1, minor2, minor3}};
}

// The alternating rows already have their halves exchanged for the cofactors.
// Their direct products are shared with that kernel; only the other pairings
// need fresh products. Keep the independent determinant's reduction order.
template <class V>
HX_FORCE_INLINE f64 check_from_rows(const Cofactors<V>& k) noexcept {
    const auto products = [](V pair) {
        return std::bit_cast<Vec4d>(mul(pair, swap_neighbours(swap_halves(pair))));
    };
    const V top = mul(k.row0, k.row1);
    const V bottom = mul(k.row2, k.row3);
    const auto across = products(sub(low_halves(top, bottom), high_halves(top, bottom)));
#if defined(COGITAR_WIDE_INVERSE)
    if constexpr (std::is_same_v<V, NativeDoubleLanes>) {
        // A cyclic shift forms all adjacent minors together. The wraparound
        // minor has the opposite sign, so subtract its products below.
        const auto cyclic = [](V a, V b) {
            const V next_b{_mm256_permute4x64_pd(b.lanes, _MM_SHUFFLE(2, 1, 0, 3))};
            const V next_a{_mm256_permute4x64_pd(a.lanes, _MM_SHUFFLE(0, 3, 2, 1))};
            return sub(mul(a, next_b), mul(next_a, swap_halves(b)));
        };
        const V upper = cyclic(k.row0, k.row1);
        const V lower = cyclic(k.row2, k.row3);
        const auto around = std::bit_cast<Vec4d>(mul(upper, swap_halves(lower)));
        return around.x - across.x - around.w - around.y - across.y + around.z;
    }
#endif
    const V diagonal_top = mul(k.row0, swap_neighbours(k.row1));
    const V diagonal_bottom = mul(k.row2, swap_neighbours(k.row3));
    const auto diagonal = products(sub(low_halves(diagonal_top, diagonal_bottom),
                                       swap_neighbours(high_halves(diagonal_top, diagonal_bottom))));
    const V near_top = mul(k.row0, swap_halves(swap_neighbours(k.row1)));
    const V near_bottom = mul(k.row2, swap_halves(swap_neighbours(k.row3)));
    const auto adjacent = products(sub(even_lanes(near_top, near_bottom),
                                       odd_lanes(near_top, near_bottom)));
    return adjacent.x - across.x + diagonal.x + diagonal.y - across.y + adjacent.y;
}

template <class V, class M>
HX_FORCE_INLINE auto checked_determinant(const M& m) noexcept {
    using Vec = std::remove_cvref_t<decltype(m.columns[0])>;
    if constexpr (std::is_same_v<V, Vec>) {
        return determinant(m);
    } else {
        // Interleave the top and bottom minors (s_i,c_i,s_j,c_j). A column times its
        // neighbour-swapped partner supplies both products of each 2x2 determinant.
        const auto pair = [](V a, V b) {
            return sub(even_lanes(a, b), odd_lanes(a, b));
        };
        const V a = std::bit_cast<V>(m.columns[0]);
        const V b = std::bit_cast<V>(m.columns[1]);
        const V c = std::bit_cast<V>(m.columns[2]);
        const V d = swap_neighbours(std::bit_cast<V>(m.columns[3]));
        const V first = pair(mul(a, swap_neighbours(b)), mul(a, swap_neighbours(c)));
        const V middle = pair(mul(a, d), mul(b, swap_neighbours(c)));
        const V last = pair(mul(b, d), mul(c, d));
        const Vec outer = std::bit_cast<Vec>(mul(first, swap_neighbours(swap_halves(last))));
        const Vec inner = std::bit_cast<Vec>(mul(middle, swap_neighbours(swap_halves(middle))));
        // Same six products and left-to-right reduction as determinant_from_minors.
        return outer.x - outer.z + inner.x + inner.y - outer.w + outer.y;
    }
}

template <class V>
HX_FORCE_INLINE V abs_lanes(V value) noexcept {
    return {.x = std::fabs(value.x), .y = std::fabs(value.y),
            .z = std::fabs(value.z), .w = std::fabs(value.w)};
}

template <class V>
HX_FORCE_INLINE bool all_zero(V value) noexcept {
    return value.x == 0 && value.y == 0 && value.z == 0 && value.w == 0;
}

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
HX_FORCE_INLINE NativeLanes abs_lanes(NativeLanes value) noexcept {
    return _mm_andnot_ps(_mm_set1_ps(-0.0f), value);
}

HX_FORCE_INLINE NativeDoubleLanes abs_lanes(NativeDoubleLanes value) noexcept {
#if defined(COGITAR_WIDE_INVERSE)
    return {_mm256_andnot_pd(_mm256_set1_pd(-0.0), value.lanes)};
#else
    return {_mm_andnot_pd(_mm_set1_pd(-0.0), value.low),
            _mm_andnot_pd(_mm_set1_pd(-0.0), value.high)};
#endif
}

HX_FORCE_INLINE bool all_zero(NativeLanes value) noexcept {
    return _mm_movemask_ps(_mm_cmpeq_ps(value, _mm_setzero_ps())) == 15;
}

HX_FORCE_INLINE bool all_zero(NativeDoubleLanes value) noexcept {
#if defined(COGITAR_WIDE_INVERSE)
    return _mm256_movemask_pd(_mm256_cmp_pd(value.lanes, _mm256_setzero_pd(), _CMP_EQ_OQ)) == 15;
#else
    return _mm_movemask_pd(_mm_cmpeq_pd(_mm_add_pd(value.low, value.high), _mm_setzero_pd())) == 3;
#endif
}
#elif defined(HX_USE_NEON)
HX_FORCE_INLINE NativeLanes abs_lanes(NativeLanes value) noexcept {
    return vabsq_f32(value);
}

HX_FORCE_INLINE NativeDoubleLanes abs_lanes(NativeDoubleLanes value) noexcept {
    return {vabsq_f64(value.low), vabsq_f64(value.high)};
}

HX_FORCE_INLINE bool all_zero(NativeLanes value) noexcept {
    return vminvq_u32(vceqzq_f32(value)) != 0;
}

HX_FORCE_INLINE bool all_zero(NativeDoubleLanes value) noexcept {
    return vaddvq_f64(vaddq_f64(value.low, value.high)) == 0;
}
#endif

template <class V, class M>
#if defined(__GNUC__) || defined(__clang__)
[[gnu::noinline, gnu::cold]]
#else
HX_NOINLINE
#endif
M inverse_checked_fallback(const M& m) noexcept {
    using Vec = std::remove_cvref_t<decltype(m.columns[0])>;
    using F = decltype(Vec::x);
    const V c0 = std::bit_cast<V>(m.columns[0]);
    const V c1 = std::bit_cast<V>(m.columns[1]);
    const V c2 = std::bit_cast<V>(m.columns[2]);
    const V c3 = std::bit_cast<V>(m.columns[3]);
    const Cofactors<V> k = cofactors_of(c0, c1, c2, c3);
    const Vec terms = std::bit_cast<Vec>(mul(k.row0, k.minors[0]));
    const F det = (terms.x + terms.y) + (terms.z + terms.w);
    const F checked_det = [&] {
        if constexpr (std::is_same_v<F, f64>) {
            return check_from_rows(k);
        } else {
            return checked_determinant<V>(m);
        }
    }();
    HX_ASSERT(std::isfinite(checked_det));
    HX_ASSERT(checked_det != F{0});
    const F reciprocal = F{1} / det;
    const V scale = std::bit_cast<V>(Vec{.x = reciprocal, .y = reciprocal, .z = reciprocal,
                                         .w = reciprocal});
    const V col0 = mul(k.minors[0], scale);
    const V col1 = mul(k.minors[1], scale);
    const V col2 = mul(k.minors[2], scale);
    const V col3 = mul(k.minors[3], scale);
    // x - x is zero only when x is finite, so one sum checks all sixteen results.
    HX_ASSERT(all_zero(
        add(add(sub(col0, col0), sub(col1, col1)), add(sub(col2, col2), sub(col3, col3)))));
    return M{{std::bit_cast<Vec>(col0), std::bit_cast<Vec>(col1),
              std::bit_cast<Vec>(col2), std::bit_cast<Vec>(col3)}};
}

template <class V, class M>
HX_FORCE_INLINE M inverse_with(const M& m) noexcept {
    using Vec = std::remove_cvref_t<decltype(m.columns[0])>;
    using F = decltype(Vec::x);
    const V c0 = std::bit_cast<V>(m.columns[0]);
    const V c1 = std::bit_cast<V>(m.columns[1]);
    const V c2 = std::bit_cast<V>(m.columns[2]);
    const V c3 = std::bit_cast<V>(m.columns[3]);
#if HX_ASSERT_LEVEL >= 1
    // Compute the row one-norm product before cofactors so c0..c3 die before cofactor register pressure.
    const Vec row_l1 = std::bit_cast<Vec>(
        add(add(abs_lanes(c0), abs_lanes(c1)), add(abs_lanes(c2), abs_lanes(c3))));
    const F row_prod = (row_l1.x * row_l1.y) * (row_l1.z * row_l1.w);
#endif

    V row0, row1, row2, row3;
#if defined(COGITAR_WIDE_INVERSE)
    if constexpr (std::is_same_v<V, NativeDoubleLanes>) {
        const V ab{_mm256_unpacklo_pd(c0.lanes, c1.lanes)};
        const V cd{_mm256_unpacklo_pd(c2.lanes, c3.lanes)};
        const V ef{_mm256_unpackhi_pd(c0.lanes, c1.lanes)};
        const V gh{_mm256_unpackhi_pd(c2.lanes, c3.lanes)};
        row0 = low_halves(ab, cd);
        row1 = low_halves(gh, ef);
        row2 = high_halves(ab, cd);
        row3 = high_halves(gh, ef);
    } else
#endif
    {
        const V ab = low_halves(c0, c1);
        const V cd = low_halves(c2, c3);
        row0 = even_lanes(ab, cd);
        row1 = odd_lanes(cd, ab);
        const V ef = high_halves(c0, c1);
        const V gh = high_halves(c2, c3);
        row2 = even_lanes(ef, gh);
        row3 = odd_lanes(gh, ef);
    }

    V tmp = swap_neighbours(mul(row2, row3));
    V minor0 = mul(row1, tmp);
    V minor1 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(mul(row1, tmp), minor0);
    minor1 = swap_halves(sub(mul(row0, tmp), minor1));

    tmp = swap_neighbours(mul(row1, row2));
    minor0 = add(mul(row3, tmp), minor0);
    V minor3 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(minor0, mul(row3, tmp));
    minor3 = swap_halves(sub(mul(row0, tmp), minor3));

    tmp = swap_neighbours(mul(swap_halves(row1), row3));
    row2 = swap_halves(row2);
    minor0 = add(mul(row2, tmp), minor0);
    V minor2 = mul(row0, tmp);
    tmp = swap_halves(tmp);
    minor0 = sub(minor0, mul(row2, tmp));
    minor2 = swap_halves(sub(mul(row0, tmp), minor2));

    // Start 1/det once minor0 is ready so the division overlaps with the remaining cofactors.
    const Vec terms = std::bit_cast<Vec>(mul(row0, minor0));
    const F det = (terms.x + terms.y) + (terms.z + terms.w);
    const F reciprocal = F{1} / det;
    const V scale = std::bit_cast<V>(Vec{.x = reciprocal, .y = reciprocal, .z = reciprocal,
                                         .w = reciprocal});
#if HX_ASSERT_LEVEL >= 1
    constexpr F min_prod = std::is_same_v<F, f64> ? F{0x1p-900} : F{0x1p-100f};
    constexpr F err_factor = std::is_same_v<F, f64> ? F{0x1p-44} : F{0x1p-15f};
    const bool det_ok =
        (row_prod >= min_prod) && std::isfinite(det) && (std::fabs(det) > row_prod * err_factor);
#endif

    tmp = swap_neighbours(mul(row0, row1));
    minor2 = add(mul(row3, tmp), minor2);
    minor3 = sub(mul(row2, tmp), minor3);
    tmp = swap_halves(tmp);
    minor2 = sub(mul(row3, tmp), minor2);
    minor3 = sub(minor3, mul(row2, tmp));

    tmp = swap_neighbours(mul(row0, row3));
    minor1 = sub(minor1, mul(row2, tmp));
    minor2 = add(mul(row1, tmp), minor2);
    tmp = swap_halves(tmp);
    minor1 = add(mul(row2, tmp), minor1);
    minor2 = sub(minor2, mul(row1, tmp));

    tmp = swap_neighbours(mul(row0, row2));
    minor1 = add(mul(row3, tmp), minor1);
    minor3 = sub(minor3, mul(row1, tmp));
    tmp = swap_halves(tmp);
    minor1 = sub(minor1, mul(row3, tmp));
    minor3 = add(mul(row1, tmp), minor3);

    const V col0 = mul(minor0, scale);
    const V col1 = mul(minor1, scale);
    const V col2 = mul(minor2, scale);
    const V col3 = mul(minor3, scale);
#if HX_ASSERT_LEVEL >= 1
    // A finite sum of four floats proves all four summands finite; overflow or non-finite values
    // tail-call the exact checked fallback with nothing live across it.
    const V out_sum = add(add(col0, col1), add(col2, col3));
    const bool out_ok = all_zero(sub(out_sum, out_sum));
    if (HX_EXPECT(!(det_ok && out_ok), 0)) {
        return inverse_checked_fallback<V>(m);
    }
#endif
    return M{{std::bit_cast<Vec>(col0), std::bit_cast<Vec>(col1),
              std::bit_cast<Vec>(col2), std::bit_cast<Vec>(col3)}};
}

#if defined(COGITAR_WIDE_INVERSE)
#pragma clang attribute pop
#endif

}

Mat3x4 mat3x4_from_rotation(Quat q) noexcept {
    HX_ASSERT(is_finite(q));
    HX_ASSERT(detail::abs_f32(dot(q, q) - 1.0f) <= unit_quat_tolerance);
    const f32 xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const f32 xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const f32 xw = q.x * q.w, yw = q.y * q.w, zw = q.z * q.w;
    return Mat3x4{{{.x = 1.0f - 2.0f * (yy + zz), .y = 2.0f * (xy + zw), .z = 2.0f * (xz - yw)},
                   {.x = 2.0f * (xy - zw), .y = 1.0f - 2.0f * (xx + zz), .z = 2.0f * (yz + xw)},
                   {.x = 2.0f * (xz + yw), .y = 2.0f * (yz - xw), .z = 1.0f - 2.0f * (xx + yy)},
                   {.x = 0.0f, .y = 0.0f, .z = 0.0f}}};
}

Mat3x4 mat3x4_from_trs(Vec3 translation_m, Quat unit_rotation, Vec3 scale) noexcept {
    HX_ASSERT(is_finite(translation_m));
    HX_ASSERT(is_finite(scale));
    const Mat3x4 rotation = mat3x4_from_rotation(unit_rotation);
    return Mat3x4{{rotation.columns[0] * scale.x, rotation.columns[1] * scale.y,
                   rotation.columns[2] * scale.z, translation_m}};
}

// Largest-diagonal extraction follows GLM 1.0.1 gtc/quaternion.inl quat_cast.
Quat quat_from_mat3x4(const Mat3x4& rotation_affine) noexcept {
    const Vec3& c0 = rotation_affine.columns[0];
    const Vec3& c1 = rotation_affine.columns[1];
    const Vec3& c2 = rotation_affine.columns[2];
    HX_ASSERT(is_finite(c0) && is_finite(c1) && is_finite(c2) && is_finite(rotation_affine.columns[3]));
    HX_ASSERT(detail::abs_f32(length(c0) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_ASSERT(detail::abs_f32(length(c1) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_ASSERT(detail::abs_f32(length(c2) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_ASSERT(detail::abs_f32(dot(c0, c1)) <= unit_axis_tolerance);
    HX_ASSERT(detail::abs_f32(dot(c0, c2)) <= unit_axis_tolerance);
    HX_ASSERT(detail::abs_f32(dot(c1, c2)) <= unit_axis_tolerance);
    HX_ASSERT(detail::abs_f32(dot(c0, cross(c1, c2)) - 1.0f) <= mat3x4_from_rotation_column_slop);
    const f32 m00 = c0.x;
    const f32 m01 = c1.x;
    const f32 m02 = c2.x;
    const f32 m10 = c0.y;
    const f32 m11 = c1.y;
    const f32 m12 = c2.y;
    const f32 m20 = c0.z;
    const f32 m21 = c1.z;
    const f32 m22 = c2.z;
    const f32 four_x = m00 - m11 - m22;
    const f32 four_y = m11 - m00 - m22;
    const f32 four_z = m22 - m00 - m11;
    const f32 four_w = m00 + m11 + m22;
    u32 biggest = 0;
    f32 four_biggest = four_w;
    if (four_x > four_biggest) {
        four_biggest = four_x;
        biggest = 1;
    }
    if (four_y > four_biggest) {
        four_biggest = four_y;
        biggest = 2;
    }
    if (four_z > four_biggest) {
        four_biggest = four_z;
        biggest = 3;
    }
    const f32 biggest_val = std::sqrt(four_biggest + 1.0f) * 0.5f;
    HX_ASSERT(std::isfinite(biggest_val));
    HX_ASSERT(biggest_val > 0.0f);
    const f32 mult = 0.25f / biggest_val;
    Quat q{};
    switch (biggest) {
    case 0:
        q = Quat{.x = (m21 - m12) * mult,
                 .y = (m02 - m20) * mult,
                 .z = (m10 - m01) * mult,
                 .w = biggest_val};
        break;
    case 1:
        q = Quat{.x = biggest_val,
                 .y = (m01 + m10) * mult,
                 .z = (m02 + m20) * mult,
                 .w = (m21 - m12) * mult};
        break;
    case 2:
        q = Quat{.x = (m01 + m10) * mult,
                 .y = biggest_val,
                 .z = (m12 + m21) * mult,
                 .w = (m02 - m20) * mult};
        break;
    default:
        q = Quat{.x = (m02 + m20) * mult,
                 .y = (m12 + m21) * mult,
                 .z = biggest_val,
                 .w = (m10 - m01) * mult};
        break;
    }
    return normalize(q);
}

namespace {

template <class M, class S>
M inverse_basis(const M& m, S det) noexcept {
    const S reciprocal = S(1) / det;
    const auto& [a, b, c] = m.columns;
    return transpose(M{{cross(b, c) * reciprocal, cross(c, a) * reciprocal,
                        cross(a, b) * reciprocal}});
}

template <class M>
std::optional<M> checked_inverse(const M& m) noexcept {
    const auto det = determinant(m);
    if (!std::isfinite(det) || det == 0) return std::nullopt;
    const M result = inverse_basis(m, det);
    for (const auto& column : result.columns) {
        if (!is_finite(column)) return std::nullopt;
    }
    return result;
}

template <class M>
M require_inverse(const M& m) noexcept {
#if HX_ASSERT_LEVEL >= 1
    const auto result = try_inverse(m);
    HX_CHECK(result.has_value());
    return *result;
#else
    // Match unchecked affine inversion, including non-finite results on singular inputs.
    return inverse_basis(m, determinant(m));
#endif
}

}

std::optional<Mat3> try_inverse(const Mat3& m) noexcept {
    return checked_inverse(m);
}

std::optional<Mat3d> try_inverse(const Mat3d& m) noexcept {
    return checked_inverse(m);
}

Mat3 inverse(const Mat3& m) noexcept {
    return require_inverse(m);
}

Mat3d inverse(const Mat3d& m) noexcept {
    return require_inverse(m);
}

Mat3x4 inverse(const Mat3x4& m) noexcept {
    const f32 det = determinant(m);
    HX_ASSERT(std::isfinite(det));
    HX_ASSERT(det != 0.0f);
    const auto basis = inverse_basis(linear(m), det);
    const auto& [c0, c1, c2] = basis.columns;
    const Vec3 t = m.columns[3];
    const Vec3 translation = -(c0 * t.x + c1 * t.y + c2 * t.z);
    // Every basis element is multiplied into the translation, and Inf times zero is NaN, so a
    // finite translation proves all twelve results finite.
    HX_ASSERT(is_finite(translation));
    return Mat3x4{{c0, c1, c2, translation}};
}

f32 determinant(const Mat4x4& m) noexcept {
    return determinant_from_minors(compute_minors(load_rows(m)));
}

f64 determinant(const Mat4x4d& m) noexcept {
    return determinant_from_minors(compute_minors(load_rows(m)));
}

namespace detail {

COGITAR_INVERSE_TARGET Mat4x4d inverse_f64_unfused(const Mat4x4d& m) noexcept {
#if defined(HX_USE_NEON) || (defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR))
    return inverse_with<NativeDoubleLanes>(m);
#else
    return inverse_with<Vec4d>(m);
#endif
}

#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[gnu::noinline, gnu::cold]] COGITAR_INVERSE_TARGET Mat4x4d
inverse_f64_fallback(const Mat4x4d& m) noexcept {
    return inverse_checked_fallback<NativeDoubleLanes>(m);
}
#endif

COGITAR_INVERSE_TARGET Mat4x4 inverse_f32_unfused(const Mat4x4& m) noexcept {
    return inverse_with<NativeLanes>(m);
}

#if defined(HX_MATRIX_INLINE_UNFUSED) && defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[gnu::noinline, gnu::cold]] COGITAR_INVERSE_TARGET Mat4x4
inverse_f32_fallback(const Mat4x4& m) noexcept {
    return inverse_checked_fallback<NativeLanes>(m);
}
#endif

COGITAR_INVERSE_TARGET Mat4x4 inverse_scalar(const Mat4x4& m) noexcept {
    return inverse_with<Vec4>(m);
}

COGITAR_INVERSE_TARGET Mat4x4d inverse_scalar(const Mat4x4d& m) noexcept {
    return inverse_with<Vec4d>(m);
}

// Written out here rather than through the header's inline scalar product, whose out-of-line copy
// the linker may take from a caller built with contraction.
Vec4 matrix_times_vec4_unfused(const Mat4x4& m, Vec4 v) noexcept {
#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
    return matrix_multiply_x86_column(
        std::bit_cast<__m128>(m.columns[0]), std::bit_cast<__m128>(m.columns[1]),
        std::bit_cast<__m128>(m.columns[2]), std::bit_cast<__m128>(m.columns[3]), v);
#elif defined(HX_USE_NEON)
    return matrix_multiply_neon_column(
        std::bit_cast<float32x4_t>(m.columns[0]), std::bit_cast<float32x4_t>(m.columns[1]),
        std::bit_cast<float32x4_t>(m.columns[2]), std::bit_cast<float32x4_t>(m.columns[3]), v);
#else
    const Vec4* c = m.columns;
    return {.x = ((c[0].x * v.x + c[1].x * v.y) + c[2].x * v.z) + c[3].x * v.w,
            .y = ((c[0].y * v.x + c[1].y * v.y) + c[2].y * v.z) + c[3].y * v.w,
            .z = ((c[0].z * v.x + c[1].z * v.y) + c[2].z * v.z) + c[3].z * v.w,
            .w = ((c[0].w * v.x + c[1].w * v.y) + c[2].w * v.z) + c[3].w * v.w};
#endif
}

Mat4x4 matrix_multiply_unfused(const Mat4x4& a, const Mat4x4& b) noexcept {
    return Mat4x4{{matrix_times_vec4_unfused(a, b.columns[0]),
                   matrix_times_vec4_unfused(a, b.columns[1]),
                   matrix_times_vec4_unfused(a, b.columns[2]),
                   matrix_times_vec4_unfused(a, b.columns[3])}};
}

}

}
