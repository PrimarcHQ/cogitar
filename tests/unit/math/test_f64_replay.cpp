#include "cogitar/math/mat4x4d.hpp"
#include "cogitar/math/quatd.hpp"
#include "hx/test/test.hpp"

#include <array>
#include <bit>

using namespace hx;
using namespace hx::math;

namespace {

class Digest {
public:
    template <class Word, class Value>
    void add(const Value& value) noexcept {
        constexpr usize word_count = sizeof(Value) / sizeof(Word);
        for (const Word word : std::bit_cast<std::array<Word, word_count>>(value)) {
            for (usize byte = 0; byte < sizeof(Word); ++byte) {
                const u64 octet = (static_cast<u64>(word) >> (byte * 8)) & 0xffu;
                value_ = (value_ ^ octet) * 1099511628211ull;
            }
        }
    }

    [[nodiscard]] u64 value() const noexcept { return value_; }

private:
    u64 value_ = 14695981039346656037ull;
};

}

TEST_CASE("f64_rounded_operations_keep_their_replay_words") {
    Digest inverses;
    Digest normals;
    Digest linear;
    Digest spherical;
    Digest angles;
    Digest narrowed;
    constexpr Quatd a{0.3, 0.4, 0.0, 0x1.bb67ae8584caap-1};
    constexpr Quatd b{0.0, 0.6, 0.0, -0.8};
    // These non-dyadic source values exercise rounded intermediates, not just exact arithmetic.
    for (const f64 t : {0.13, 0.29, 0.43, 0.71, 0.89}) {
        const Mat4x4d m{{{3.1, t, 0.2, -0.7}, {-0.8, 2.9, t, 0.3},
                         {t, -0.4, 3.7, 0.1}, {0.2, t, -0.3, 4.1}}};
        const Vec4d v{0.7, -2.3, t, -0.0};
        const Mat4x4d inv = inverse(m);
        const Quatd axis_angle = quat_from_axis_angle(Vec3d{0, 0, 1}, t);
        inverses.add<u64>(inv);
        normals.add<u64>(normalize(v));
        linear.add<u64>(nlerp(a, b, t));
        spherical.add<u64>(slerp(a, b, t));
        spherical.add<u64>(slerp(quatd_identity,
                                 Quatd{0.003, 0.0, 0.0, 0x1.ffff69013515bp-1}, t));
        angles.add<u64>(axis_angle);
        narrowed.add<u32>(to_f32(v));
        narrowed.add<u32>(to_f32(inv));
        narrowed.add<u32>(to_f32(axis_angle));
    }
    // This is a replay lock, separate from the independent numerical accuracy tests.
    CHECK(inverses.value() == 0x27c3784e4b2249baull);
    CHECK(normals.value() == 0x3410ba7034d69af7ull);
    CHECK(linear.value() == 0x254e5cbef3298b9eull);
    CHECK(spherical.value() == 0x568eda136ffe9d5dull);
    CHECK(angles.value() == 0xd680337be0c1006full);
    CHECK(narrowed.value() == 0xee3581894f9e1420ull);
}
