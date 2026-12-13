#pragma once

#include "cogitar/math/vecd.hpp"

#include <concepts>

namespace hx::math {

struct Vec2i {
    i32 x, y;
    friend constexpr bool operator==(Vec2i, Vec2i) noexcept = default;
};

struct Vec3i {
    i32 x, y, z;
    friend constexpr bool operator==(Vec3i, Vec3i) noexcept = default;
};

struct Vec4i {
    i32 x, y, z, w;
    friend constexpr bool operator==(Vec4i, Vec4i) noexcept = default;
};

struct Vec2u {
    u32 x, y;
    friend constexpr bool operator==(Vec2u, Vec2u) noexcept = default;
};

struct Vec3u {
    u32 x, y, z;
    friend constexpr bool operator==(Vec3u, Vec3u) noexcept = default;
};

struct Vec4u {
    u32 x, y, z, w;
    friend constexpr bool operator==(Vec4u, Vec4u) noexcept = default;
};

struct Vec3i16 {
    i16 x, y, z;
    friend constexpr bool operator==(Vec3i16, Vec3i16) noexcept = default;
};

struct Vec4u8 {
    u8 x, y, z, w;
    friend constexpr bool operator==(Vec4u8, Vec4u8) noexcept = default;
};

struct Vec2b {
    bool x, y;
    friend constexpr bool operator==(Vec2b, Vec2b) noexcept = default;
};

struct Vec3b {
    bool x, y, z;
    friend constexpr bool operator==(Vec3b, Vec3b) noexcept = default;
};

struct Vec4b {
    bool x, y, z, w;
    friend constexpr bool operator==(Vec4b, Vec4b) noexcept = default;
};

template <class V>
concept IntegerVector =
    std::is_same_v<V, Vec2i> || std::is_same_v<V, Vec3i> || std::is_same_v<V, Vec4i> ||
    std::is_same_v<V, Vec2u> || std::is_same_v<V, Vec3u> || std::is_same_v<V, Vec4u>;

template <class V>
concept BoolVector =
    std::is_same_v<V, Vec2b> || std::is_same_v<V, Vec3b> || std::is_same_v<V, Vec4b>;

namespace detail {
template <class V>
concept ComparableVector = IntegerVector<V> || FloatVector<V>;

template <class V>
constexpr usize lane_count = sizeof(V) / sizeof(decltype(V::x));

template <class V, class Two, class Three, class Four>
using SameWidth = std::conditional_t<lane_count<V> == 4, Four,
                                     std::conditional_t<lane_count<V> == 3, Three, Two>>;

template <class V>
using LaneMask = SameWidth<V, Vec2b, Vec3b, Vec4b>;

template <class R, class F, class... V>
constexpr R lanes(F f, V... v) noexcept {
    if constexpr (requires(R r) { r.w; })
        return {f(v.x...), f(v.y...), f(v.z...), f(v.w...)};
    else if constexpr (requires(R r) { r.z; })
        return {f(v.x...), f(v.y...), f(v.z...)};
    else
        return {f(v.x...), f(v.y...)};
}

template <IntegerVector V>
constexpr V broadcast(decltype(V::x) x) noexcept {
    return lanes<V>([x](auto) { return x; }, V{});
}

template <class T>
constexpr void check_division(T x, T y) noexcept {
    HX_CHECK(y != 0);
    if constexpr (std::is_signed_v<T>) HX_CHECK(x != INT32_MIN || y != -1);
}
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator+(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto x, auto y) { return static_cast<decltype(x)>(u32(x) + u32(y)); }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator-(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto x, auto y) { return static_cast<decltype(x)>(u32(x) - u32(y)); }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator-(V a) noexcept {
    return V{} - a;
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator*(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto x, auto y) { return static_cast<decltype(x)>(u32(x) * u32(y)); }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator/(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto x, auto y) {
            detail::check_division(x, y);
            return x / y;
        },
        a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator%(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto x, auto y) {
            detail::check_division(x, y);
            return x % y;
        },
        a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V floor_div(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto q, auto r, auto y) { return q - ((r != 0) && ((r < 0) != (y < 0))); }, a / b, a % b,
        b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V floor_mod(V a, V b) noexcept {
    return detail::lanes<V>(
        [](auto r, auto y) { return r != 0 && ((r < 0) != (y < 0)) ? r + y : r; }, a % b, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator&(V a, V b) noexcept {
    return detail::lanes<V>([](auto x, auto y) { return x & y; }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator|(V a, V b) noexcept {
    return detail::lanes<V>([](auto x, auto y) { return x | y; }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator^(V a, V b) noexcept {
    return detail::lanes<V>([](auto x, auto y) { return x ^ y; }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V operator~(V a) noexcept {
    return detail::lanes<V>([](auto x) { return ~x; }, a);
}

#define HX_INTEGER_SCALARS(fn)                                                                     \
    template <IntegerVector V>                                                                     \
    [[nodiscard]] constexpr V fn(V a, decltype(V::x) b) noexcept {                                 \
        return fn(a, detail::broadcast<V>(b));                                                     \
    }                                                                                              \
    template <IntegerVector V>                                                                     \
    [[nodiscard]] constexpr V fn(decltype(V::x) a, V b) noexcept {                                 \
        return fn(detail::broadcast<V>(a), b);                                                     \
    }
HX_INTEGER_SCALARS(operator+)
HX_INTEGER_SCALARS(operator-)
HX_INTEGER_SCALARS(operator*)
HX_INTEGER_SCALARS(operator/)
HX_INTEGER_SCALARS(operator%)
HX_INTEGER_SCALARS(operator&)
HX_INTEGER_SCALARS(operator|)
HX_INTEGER_SCALARS(operator^)
HX_INTEGER_SCALARS(floor_div)
HX_INTEGER_SCALARS(floor_mod)
#undef HX_INTEGER_SCALARS

template <IntegerVector V, std::integral Count>
[[nodiscard]] constexpr V operator<<(V a, Count count) noexcept {
    HX_CHECK(count >= 0 && count < 32);
    return detail::lanes<V>([count](auto x) { return static_cast<decltype(x)>(u32(x) << count); },
                            a);
}

template <IntegerVector V, std::integral Count>
[[nodiscard]] constexpr V operator>>(V a, Count count) noexcept {
    HX_CHECK(count >= 0 && count < 32);
    return detail::lanes<V>([count](auto x) { return x >> count; }, a);
}

template <IntegerVector V>
[[nodiscard]] constexpr V min(V a, V b) noexcept {
    return detail::lanes<V>([](auto x, auto y) { return x < y ? x : y; }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V max(V a, V b) noexcept {
    return detail::lanes<V>([](auto x, auto y) { return x > y ? x : y; }, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr V clamp(V a, V low, V high) noexcept {
    return min(max(a, low), high);
}

template <IntegerVector V>
[[nodiscard]] constexpr V abs_wrapping(V a) noexcept {
    return detail::lanes<V>(
        [](auto x) { return x < 0 ? static_cast<decltype(x)>(0u - u32(x)) : x; }, a);
}

template <IntegerVector V>
[[nodiscard]] constexpr V abs(V a) noexcept {
    return detail::lanes<V>(
        [](auto x) {
            if constexpr (std::is_signed_v<decltype(x)>) HX_CHECK(x != INT32_MIN);
            return x < 0 ? -x : x;
        },
        a);
}

template <IntegerVector V>
[[nodiscard]] constexpr auto sum(V a) noexcept {
    u32 s = u32(a.x) + u32(a.y);
    if constexpr (requires { a.z; }) s += u32(a.z);
    if constexpr (requires { a.w; }) s += u32(a.w);
    return static_cast<decltype(a.x)>(s);
}

template <IntegerVector V>
    requires std::is_signed_v<decltype(V::x)>
[[nodiscard]] constexpr i64 dot_i64(V a, V b) noexcept {
    // Sign extension before unsigned multiplication preserves the low 64 bits.
    u64 s = u64(a.x) * u64(b.x) + u64(a.y) * u64(b.y);
    if constexpr (requires { a.z; }) s += u64(a.z) * u64(b.z);
    if constexpr (requires { a.w; }) s += u64(a.w) * u64(b.w);
    return static_cast<i64>(s);
}

template <IntegerVector V>
    requires std::is_signed_v<decltype(V::x)>
[[nodiscard]] constexpr i64 length_squared_i64(V a) noexcept {
    return dot_i64(a, a);
}

template <IntegerVector V>
[[nodiscard]] constexpr bool lexicographic_less(V a, V b) noexcept {
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    if constexpr (requires { a.z; })
        if (a.z != b.z) return a.z < b.z;
    if constexpr (requires { a.w; }) return a.w < b.w;
    return false;
}

[[nodiscard]] constexpr u32 hash(Vec3i a) noexcept {
    // Feed FNV-1a low bytes first so the result is independent of host byte order.
    u32 h = 2166136261u;
    const i32 coordinates[]{a.x, a.y, a.z};
    for (i32 x : coordinates)
        for (int shift = 0; shift < 32; shift += 8)
            h = (h ^ ((u32(x) >> shift) & 255u)) * 16777619u;
    return h;
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto less(V a, V b) noexcept {
    return detail::lanes<detail::LaneMask<V>>([](auto x, auto y) { return x < y; }, a, b);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto less_equal(V a, V b) noexcept {
    return detail::lanes<detail::LaneMask<V>>([](auto x, auto y) { return x <= y; }, a, b);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto greater(V a, V b) noexcept {
    return less(b, a);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto greater_equal(V a, V b) noexcept {
    return less_equal(b, a);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto equal(V a, V b) noexcept {
    return detail::lanes<detail::LaneMask<V>>([](auto x, auto y) { return x == y; }, a, b);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr auto not_equal(V a, V b) noexcept {
    return detail::lanes<detail::LaneMask<V>>([](auto x, auto y) { return x != y; }, a, b);
}

template <BoolVector V>
[[nodiscard]] constexpr bool any(V a) noexcept {
    return a != V{};
}

template <BoolVector V>
[[nodiscard]] constexpr bool all(V a) noexcept {
    return a == detail::lanes<V>([](bool) { return true; }, a);
}

template <detail::ComparableVector V>
[[nodiscard]] constexpr V select(detail::LaneMask<V> mask, V a, V b) noexcept {
    return detail::lanes<V>([](bool m, auto x, auto y) { return m ? x : y; }, mask, a, b);
}

template <IntegerVector V>
[[nodiscard]] constexpr auto to_f32(V a) noexcept {
    return detail::lanes<detail::SameWidth<V, Vec2, Vec3, Vec4>>(
        [](auto x) { return static_cast<f32>(x); }, a);
}

template <IntegerVector V>
[[nodiscard]] constexpr auto to_f64(V a) noexcept {
    return detail::lanes<detail::SameWidth<V, Vec2d, Vec3d, Vec4d>>(
        [](auto x) { return static_cast<f64>(x); }, a);
}

namespace detail {
enum class IntegerRounding { trunc, floor, ceil, nearest };
template <class V>
concept RealVector = FloatVector<V> || DoubleVector<V>;

template <class T, IntegerRounding mode, RealVector V>
constexpr auto rounded_integer(V a) noexcept {
    using R = std::conditional_t<std::is_signed_v<T>, SameWidth<V, Vec2i, Vec3i, Vec4i>,
                                 SameWidth<V, Vec2u, Vec3u, Vec4u>>;
    return lanes<R>(
        [](auto lane) {
            const f64 x = static_cast<f64>(lane);
            constexpr i64 low = std::numeric_limits<T>::min(), high = std::numeric_limits<T>::max();
            // Allow a fractional overhang, but reject non-finite values before the first cast.
            HX_CHECK(x > low - 1 && x < high + 1);
            i64 n = static_cast<i64>(x);
            const f64 fraction = x - static_cast<f64>(n);
            if constexpr (mode == IntegerRounding::floor) n -= fraction < 0;
            if constexpr (mode == IntegerRounding::ceil) n += fraction > 0;
            if constexpr (mode == IntegerRounding::nearest) {
                const f64 magnitude = fraction < 0 ? -fraction : fraction;
                if (magnitude > 0.5 || (magnitude == 0.5 && n % 2 != 0)) n += fraction < 0 ? -1 : 1;
            }
            HX_CHECK(low <= n && n <= high);
            return static_cast<T>(n);
        },
        a);
}
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto trunc_to_i32(V a) noexcept {
    return detail::rounded_integer<i32, detail::IntegerRounding::trunc>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto floor_to_i32(V a) noexcept {
    return detail::rounded_integer<i32, detail::IntegerRounding::floor>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto ceil_to_i32(V a) noexcept {
    return detail::rounded_integer<i32, detail::IntegerRounding::ceil>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto round_to_i32(V a) noexcept {
    return detail::rounded_integer<i32, detail::IntegerRounding::nearest>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto trunc_to_u32(V a) noexcept {
    return detail::rounded_integer<u32, detail::IntegerRounding::trunc>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto floor_to_u32(V a) noexcept {
    return detail::rounded_integer<u32, detail::IntegerRounding::floor>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto ceil_to_u32(V a) noexcept {
    return detail::rounded_integer<u32, detail::IntegerRounding::ceil>(a);
}

template <detail::RealVector V>
[[nodiscard]] constexpr auto round_to_u32(V a) noexcept {
    return detail::rounded_integer<u32, detail::IntegerRounding::nearest>(a);
}

[[nodiscard]] constexpr Vec3i16 narrow_to_i16(Vec3i a) noexcept {
    return detail::lanes<Vec3i16>(
        [](i32 x) {
            HX_CHECK(INT16_MIN <= x && x <= INT16_MAX);
            return static_cast<i16>(x);
        },
        a);
}

[[nodiscard]] constexpr Vec3i widen(Vec3i16 a) noexcept {
    return {a.x, a.y, a.z};
}

[[nodiscard]] constexpr Vec4u widen(Vec4u8 a) noexcept {
    return {a.x, a.y, a.z, a.w};
}
}
