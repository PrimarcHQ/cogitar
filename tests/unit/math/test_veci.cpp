#include "cogitar/math/veci.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"

#include <array>
#include <bit>
#include <span>

using namespace hx;
using namespace hx::math;

namespace {
constexpr i32 lo = INT32_MIN;
constexpr i32 hi = INT32_MAX;

template <class V, class T, usize N>
constexpr bool packed = sizeof(V) == N * sizeof(T) && alignof(V) == alignof(T);
static_assert(packed<Vec2i, i32, 2> && packed<Vec3i, i32, 3> && packed<Vec4i, i32, 4>);
static_assert(packed<Vec2u, u32, 2> && packed<Vec3u, u32, 3> && packed<Vec4u, u32, 4>);
static_assert(packed<Vec2b, bool, 2> && packed<Vec3b, bool, 3> && packed<Vec4b, bool, 4>);
static_assert(packed<Vec3i16, i16, 3> && packed<Vec4u8, u8, 4>);
static_assert((Vec2i{hi, 0} + 1).x == lo);
static_assert((Vec2i{65536, 0} * 65536).x == 0);

template <class V>
constexpr bool has_i64_reduction =
    requires(V v) { dot_i64(v, v); } || requires(V v) { length_squared_i64(v); };
static_assert(!has_i64_reduction<Vec2u> && !has_i64_reduction<Vec3u> && !has_i64_reduction<Vec4u>);
}

TEST_CASE("integer vectors wrap at lane width but widen before dot products") {
    volatile i32 max_lane = hi;
    volatile i32 factor = 65536;
    CHECK((Vec2i{max_lane, 0} + 1).x == lo);
    const Vec2i a{factor, 0};
    CHECK((a * a).x == 0);
    CHECK(dot_i64(a, a) == 4294967296LL);
    CHECK(dot_i64(Vec3i{-2, 3, 4}, Vec3i{5, -1, 2}) == -5);
    CHECK(dot_i64(Vec2i{lo, lo}, Vec2i{lo, lo}) == INT64_MIN);
    CHECK(dot_i64(Vec3i{lo, lo, lo}, Vec3i{lo, lo, lo}) == -4611686018427387904LL);
    CHECK(length_squared_i64(Vec3i{lo, lo, lo}) == -4611686018427387904LL);
    CHECK(length_squared_i64(Vec4i{lo, lo, lo, lo}) == 0);
    CHECK(sum(Vec3i{hi, 1, 0}) == lo);
    CHECK((-Vec2i{lo, 2} == Vec2i{lo, -2}));
    CHECK((abs_wrapping(Vec2i{lo, -2}) == Vec2i{lo, 2}));
    CHECK((Vec2u{0, 2} - 1 == Vec2u{UINT32_MAX, 1}));
    CHECK((3 - Vec2i{lo, -2} == Vec2i{lo + 3, 5}));
    CHECK((abs(Vec2i{-3, 4}) == Vec2i{3, 4}));
    CHECK((widen(Vec4u8{255, 0, 128, 1}) == Vec4u{255, 0, 128, 1}));
    CHECK(((Vec2u{2, 3} | 1u) ^ 2u) == (Vec2u{1, 1}));
    CHECK(((Vec2i{-4, 4} >> 1) == Vec2i{-2, 2}));
    CHECK(((Vec2i{1, 2} << 31) == Vec2i{lo, 0}));
    CHECK(((~Vec2u{0, 1} & 3u) == Vec2u{3, 2}));
    CHECK((clamp(Vec2i{-4, 5}, Vec2i{-2, 0}, Vec2i{1, 3}) == Vec2i{-2, 3}));
    CHECK(lexicographic_less(Vec3i{1, 2, 9}, Vec3i{1, 3, 0}));
    CHECK(hash(Vec3i{-2, 3, 4}) == 0xa222d847u);
}

TEST_CASE("integer vectors distinguish grid cells from truncating quotients") {
    const Vec2i a{-1, -16};
    CHECK((floor_div(a, 16) == Vec2i{-1, -1}));
    CHECK((floor_mod(a, 16) == Vec2i{15, 0}));
    CHECK((a / 16 == Vec2i{0, -1}));
    CHECK((a % 16 == Vec2i{-1, 0}));
    CHECK((floor_mod(Vec2i{1, -1}, -16) == Vec2i{-15, -1}));
    CHECK((floor_div(Vec2u{19, 1}, 4u) == Vec2u{4, 0}));
    u32 state = 123;
    auto next = [&] {
        state = state * 1664525u + 1013904223u;
        return static_cast<i32>(state);
    };
    for (int i = 0; i < 4096; ++i) {
        const i32 x = next(), y = next();
        if (!y || (x == lo && y == -1)) continue;
        const i64 q = floor_div(Vec2i{x, 0}, y).x;
        const i64 r = floor_mod(Vec2i{x, 0}, y).x;
        // The interval and reconstruction uniquely determine the floor quotient.
        CHECK(q * y + r == x);
        CHECK((y > 0 ? 0 <= r && r < y : y < r && r <= 0));
    }
}

TEST_CASE("integer vectors retain mask order and the last packed span element") {
    const Vec4 a{1, 2, 3, 4}, b{2, 2, 1, 4};
    CHECK((less(a, b) == Vec4b{true, false, false, false}));
    CHECK((equal(a, b) == Vec4b{false, true, false, true}));
    CHECK((select(less(a, b), a, b) == Vec4{1, 2, 1, 4}));
    CHECK((select(equal(a, b), a, b) == b));
    CHECK(any(not_equal(a, b)));
    CHECK_FALSE(all(less_equal(a, b)));
    CHECK((greater(a, b) == Vec4b{false, false, true, false}));
    CHECK(all(greater_equal(a, a)));
    std::array<Vec3i, 19> data{};
    for (auto& v : std::span{data}) {
        v = select(less(v, Vec3i{1, 0, 1}), v + 2, v - 1);
    }
    for (auto v : data)
        CHECK((v == Vec3i{2, -1, 2}));
}

TEST_CASE("integer vectors round ties both ways and check range after rounding") {
    CHECK((trunc_to_i32(Vec3{-1.75f, 2.5f, 0}) == Vec3i{-1, 2, 0}));
    CHECK((trunc_to_i32(Vec2{-0x1p31f, 0}) == Vec2i{lo, 0}));
    CHECK((round_to_i32(Vec4{0.5f, 1.5f, -0.5f, 0.49999997f}) == Vec4i{0, 2, 0, 0}));
    CHECK((round_to_i32(Vec2d{2.5, -1.5}) == Vec2i{2, -2}));
    CHECK((floor_to_i32(Vec2{-0.f, -0.25f}) == Vec2i{0, -1}));
    CHECK((ceil_to_i32(Vec2d{-1.9, 1.1}) == Vec2i{-1, 2}));
    CHECK((trunc_to_u32(Vec2d{-0.75, 4294967295.5}) == Vec2u{0, UINT32_MAX}));
    CHECK((round_to_u32(Vec2{1.5f, 2.5f}) == Vec2u{2, 2}));
    CHECK((floor_to_u32(Vec2d{1.9, 2.1}) == Vec2u{1, 2}));
    CHECK((ceil_to_u32(Vec2{-0.1f, 2.1f}) == Vec2u{0, 3}));
    const auto f = to_f32(Vec2i{16777217, 16777219});
    CHECK(std::bit_cast<u32>(f.x) == std::bit_cast<u32>(16777216.f));
    CHECK(std::bit_cast<u32>(f.y) == std::bit_cast<u32>(16777220.f));
    CHECK((to_f64(Vec2u{UINT32_MAX, 0}) == Vec2d{4294967295., 0}));
    constexpr Vec3i edge{-32768, 0, 32767};
    CHECK(widen(narrow_to_i16(edge)) == edge);
}

#if defined(HX_POSIX)
TEST_CASE("integer vectors trap before invalid arithmetic or conversion") {
    using hx::test::child_traps;
    CHECK(child_traps([] { (void)(Vec2i{1, 2} / Vec2i{1, 0}); }));
    CHECK(child_traps([] { (void)(Vec2i{lo, 2} / -1); }));
    CHECK(child_traps([] { (void)(Vec2i{lo, 2} % -1); }));
    CHECK(child_traps([] { (void)(Vec2u{} << 32); }));
    CHECK(child_traps([] { (void)(Vec2u{} << 0x100000000ULL); }));
    CHECK(child_traps([] { (void)(Vec2i{} >> -1); }));
    CHECK(child_traps([] { (void)abs(Vec2i{0, lo}); }));
    CHECK(child_traps([] { (void)trunc_to_i32(Vec2{NAN, 0}); }));
    CHECK(child_traps([] { (void)trunc_to_i32(Vec2{INFINITY, 0}); }));
    CHECK(child_traps([] { (void)trunc_to_i32(Vec2{0x1p31f, 0}); }));
    CHECK(child_traps([] { (void)trunc_to_i32(Vec2{-0x1p31f - 256.f, 0}); }));
    CHECK(child_traps([] { (void)round_to_u32(Vec2d{4294967295.5, 0}); }));
    CHECK(child_traps([] { (void)floor_to_u32(Vec2d{-0.1, 0}); }));
    CHECK(child_traps([] { (void)narrow_to_i16(Vec3i{0, 32768, 0}); }));
}
#endif
