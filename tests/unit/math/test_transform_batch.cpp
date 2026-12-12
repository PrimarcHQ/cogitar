#include "base/cpu/tier.hpp"
#include "batch.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/base/cpu.hpp"
#include "cogitar/base/types.hpp"
#include "cogitar/math/skinning_batch.hpp"
#include "cogitar/math/transform_batch.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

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
using namespace hx::math;

constexpr std::array tiers{cpu::KernelTier::scalar, cpu::KernelTier::sse4_2, cpu::KernelTier::avx2,
                           cpu::KernelTier::avx512, cpu::KernelTier::neon};
constexpr std::array<usize, 13> counts{0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 137};
constexpr const char* tier_labels[]{"scalar", "sse42", "avx2", "avx512", "neon"};
constexpr Mat3x4 matrix{{{2, 0, 0}, {1, 3, 0}, {0, -1, 4}, {5, -2, 9}}};
constexpr Vec3 input{1, 2, 3};

template <class T>
auto bits(T v) {
    return std::bit_cast<std::array<u32, sizeof(T) / sizeof(u32)>>(v);
}

template <class T>
void check_bits(const std::vector<T>& actual, const std::vector<T>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (usize i = 0; i < actual.size(); ++i)
        CHECK(bits(actual[i]) == bits(expected[i]));
}

f32 sample(test::MathRandom& rng) {
    return (rng.next_f32_unit() - 0.5f) * 8.0f;
}

Vec3 random_vec(test::MathRandom& rng) {
    return {sample(rng), sample(rng), sample(rng)};
}

template <class Matrix>
void vary(Matrix& m, test::MathRandom& rng) {
    for (auto& col : m.columns) {
        col.x = sample(rng);
        col.y = sample(rng);
        col.z = sample(rng);
        if constexpr (std::is_same_v<Matrix, Mat4x4>) col.w = sample(rng);
    }
}

template <class Run>
void every_tier(Run run) {
    const auto forced = cpu::parse_kernel_tier_name(std::getenv("COGITAR_FORCE_TIER"));
    for (const auto tier : tiers) {
        if (forced && tier != detail::batch_dispatch().tier) continue;
        if (const auto* kernels = detail::batch_kernels(tier)) {
            CAPTURE(static_cast<int>(tier));
            run(*kernels);
        }
    }
}

template <class Matrix>
void transform_public(const Matrix& m, bool point, std::span<Vec3> aos, const Vec3Soa& soa) {
    const ConstVec3Soa source{soa.x, soa.y, soa.z};
    if (point) {
        transform_points(m, aos, aos);
        transform_points(m, source, soa);
    } else {
        transform_vectors(m, aos, aos);
        transform_vectors(m, source, soa);
    }
}

template <class Matrix>
void check_composition() {
    using Function = CogitarCompose* detail::BatchKernels::*;
    const Function fn = std::is_same_v<Matrix, Mat3x4> ? &detail::BatchKernels::compose_affine
                                                       : &detail::BatchKernels::compose_full;
    test::MathRandom rng(11);
    for (const usize count : counts) {
        CAPTURE(count);
        std::vector<Matrix> parent(count), local(count), actual(count), expected(count);
        for (usize i = 0; i < count; ++i) {
            vary(parent[i], rng);
            vary(local[i], rng);
        }
        const auto& scalar = *detail::batch_kernels(cpu::KernelTier::scalar);
        (scalar.*fn)(parent.data(), local.data(), expected.data(), count);
        every_tier([&](const auto& k) {
            (k.*fn)(parent.data(), local.data(), actual.data(), count);
            check_bits(actual, expected);
        });
        actual = parent;
        compose_transforms(actual, local, actual);
        check_bits(actual, expected);
        actual = local;
        compose_transforms(parent, actual, actual);
        check_bits(actual, expected);
    }
}

}

TEST_CASE("batch transform: homogeneous roles and parent-first order") {
    Vec3 p = input;
    Mat4x4 full = extend(matrix);
    full.columns[0].w = 8;
    full.columns[3].w = 0;
    transform_points(full, {&p, 1}, {&p, 1});
    CHECK(p == Vec3{9, 1, 21});
    f32 x = 1, y = 2, z = 3;
    transform_vectors(full, {{&x, 1}, {&y, 1}, {&z, 1}}, {{&x, 1}, {&y, 1}, {&z, 1}});
    CHECK(Vec3{x, y, z} == Vec3{4, 3, 12});

    Mat3x4 local = mat3x4_identity;
    local.columns[3] = input;
    Mat3x4 result{};
    compose_transforms({&matrix, 1}, {&local, 1}, {&result, 1});
    CHECK(result.columns[3] == Vec3{9, 1, 21});
    Mat4x4 local_full = extend(local);
    Mat4x4 result_full{};
    compose_transforms({&full, 1}, {&local_full, 1}, {&result_full, 1});
    CHECK(result_full.columns[3] == Vec4{9, 1, 21, 8});
}

TEST_CASE("batch transform: scalar bits across lanes, tails and exact aliases") {
    test::MathRandom rng(12);
    // The first row's first two terms cancel only when the multiplication rounds separately.
    constexpr f32 values[]{0x1.000002p0f, -0.0f, 2, -1, -0.0f, 3, 0, -0.0f, -2, 5, -0.0f, 9};
    constexpr Mat3x4 witness = std::bit_cast<Mat3x4>(values);
    const auto& scalar = *detail::batch_kernels(cpu::KernelTier::scalar);
    for (const usize count : counts) {
        CAPTURE(count);
        for (const bool point : {false, true}) {
            CAPTURE(point);
            std::vector<Vec3> in(count), expected(count), actual(count);
            std::vector<f32> x(count), y(count), z(count), ox(count), oy(count), oz(count);
            for (usize i = 0; i < count; ++i) {
                in[i] = random_vec(rng);
                if (i % 4 == 0) in[i] = {0x1.fffffcp-1f, 1, 0};
                if (i % 4 == 1) in[i] = {0x1p-149f, 1, 1};
                x[i] = in[i].x;
                y[i] = in[i].y;
                z[i] = in[i].z;
            }
            const f32* src[]{x.data(), y.data(), z.data()};
            f32* dst[]{ox.data(), oy.data(), oz.data()};
            scalar.transform_aos(values, point, in.data(), expected.data(), count);
            const auto check_soa = [&] {
                for (usize i = 0; i < count; ++i) {
                    CHECK(bits(Vec3{ox[i], oy[i], oz[i]}) == bits(expected[i]));
                }
            };
            every_tier([&](const auto& k) {
                k.transform_aos(values, point, in.data(), actual.data(), count);
                check_bits(actual, expected);
                k.transform_soa(values, point, src, dst, count);
                check_soa();
            });
            const auto check_public = [&](const auto& m) {
                actual = in;
                ox = x;
                oy = y;
                oz = z;
                transform_public(m, point, actual, {ox, oy, oz});
                check_bits(actual, expected);
                check_soa();
            };
            check_public(witness);
            check_public(extend(witness));
        }
    }
}

TEST_CASE("batch composition: independent pairs keep scalar bits on every tier") {
    check_composition<Mat3x4>();
    check_composition<Mat4x4>();
}

TEST_CASE("batch skinning: weights are literal and translation affects only positions") {
    const std::array palette{mat3x4_identity,
                             Mat3x4{{{0, 1, 0}, {-1, 0, 0}, {0, 0, 1}, {8, 4, 0}}}};
    const SkinInfluences influences{{0, 1, 0, 1}, {0.25f, 0.25f, 0, 0}};
    Vec3 p = input;
    SkinDirections directions{{0, 1, 0}, {1, 0, 0}};
    skin_vertices(palette, {&influences, 1}, {&p, 1}, {&p, 1}, {&directions, 1}, {&directions, 1});
    CHECK(p == Vec3{1.75f, 1.75f, 1.5f});
    CHECK(directions.normal == Vec3{-0.25f, 0.25f, 0});
    CHECK(directions.tangent == Vec3{0.25f, 0.25f, 0});
}

TEST_CASE("batch skinning: slot order rounds before advancing to the next influence") {
    std::array palette{mat3x4_identity, mat3x4_identity, mat3x4_identity, mat3x4_identity};
    palette[0].columns[3].x = 0x1p25f;
    palette[1].columns[3].x = 1.0f;
    palette[2].columns[3].x = -0x1p25f;
    palette[3].columns[3].x = 1.0f;
    const SkinInfluences influences{{0, 1, 2, 3}, {1, 1, 1, 1}};
    const Vec3 origin{};
    Vec3 p{};
    skin_positions(palette, {&influences, 1}, {&origin, 1}, {&p, 1});
    CHECK(p == Vec3{1, 0, 0});
}

TEST_CASE("batch skinning: both vertex forms and in-place results keep scalar bits") {
    test::MathRandom rng(13);
    std::array<Mat3x4, 11> palette;
    for (auto& m : palette)
        vary(m, rng);
    const auto& scalar = *detail::batch_kernels(cpu::KernelTier::scalar);
    for (const usize count : counts) {
        CAPTURE(count);
        std::vector<Vec3> in(count), actual(count), expected(count);
        std::vector<SkinDirections> dirs(count), actual_dirs(count), expected_dirs(count);
        std::vector<SkinInfluences> influences(count);
        for (usize i = 0; i < count; ++i) {
            in[i] = random_vec(rng);
            dirs[i] = {random_vec(rng), random_vec(rng)};
            for (usize j = 0; j < 4; ++j) {
                influences[i].joints[j] = static_cast<u16>(rng.next_u32() % palette.size());
                influences[i].weights[j] = j <= i % 4 ? rng.next_f32_unit() : 0.0f;
            }
        }
        scalar.skin(palette.data(), influences.data(), in.data(), expected.data(), dirs.data(),
                    expected_dirs.data(), count);
        every_tier([&](const auto& k) {
            k.skin(palette.data(), influences.data(), in.data(), actual.data(), nullptr, nullptr,
                   count);
            check_bits(actual, expected);
            k.skin(palette.data(), influences.data(), in.data(), actual.data(), dirs.data(),
                   actual_dirs.data(), count);
            check_bits(actual, expected);
            check_bits(actual_dirs, expected_dirs);
        });
        actual = in;
        skin_positions(palette, influences, actual, actual);
        check_bits(actual, expected);
        actual = in;
        actual_dirs = dirs;
        skin_vertices(palette, influences, actual, actual, actual_dirs, actual_dirs);
        check_bits(actual, expected);
        check_bits(actual_dirs, expected_dirs);
    }
}

TEST_CASE("batch transforms and skinning: forced public dispatch selects the requested tier") {
    const auto forced = cpu::parse_kernel_tier_name(std::getenv("COGITAR_FORCE_TIER"));
    MESSAGE("transform and skin public tier: " <<
            std::string(tier_labels[static_cast<usize>(detail::batch_dispatch().tier)]));
    every_tier([](const auto& k) {
        MESSAGE("transform and skin oracle comparison tier: " <<
                std::string(tier_labels[static_cast<usize>(k.tier)]));
    });
    if (forced && detail::batch_kernels(*forced)) CHECK(detail::batch_dispatch().tier == *forced);
}

TEST_CASE("batch DQS skinning: a 90 degree twist preserves radius unlike LBS") {
    constexpr Mat3x4 twist{{{0, 0, -1}, {0, 1, 0}, {1, 0, 0}, {0, 2, 0}}};
    Mat3x4 base = mat3x4_identity;
    base.columns[3].y = 2;
    const std::array matrices{base, twist};
    const std::array palette{dual_quat_from_rigid(base), dual_quat_from_rigid(twist)};
    const SkinInfluences weights{{0, 1, 0, 1}, {0.5f, 0.5f, 0, 0}};
    constexpr Vec3 point{1, 0, 0};
    constexpr SkinDirections directions{{0, 2, 0}, {1, 0, 0}};
    Vec3 lbs{}, dqs{};
    SkinDirections frame{};
    skin_positions(matrices, {&weights, 1}, {&point, 1}, {&lbs, 1});
    skin_vertices_dqs(palette, {&weights, 1}, {&point, 1}, {&dqs, 1},
                      {&directions, 1}, {&frame, 1});

    // Chord midpoint versus the 45 degree arc midpoint; allow f32 rounding in the blend.
    constexpr f32 diagonal = 0.7071067811865475f;
    constexpr f32 tolerance = 5e-7f;
    CHECK(lbs == Vec3{0.5f, 2, -0.5f});
    CHECK(std::abs(length(lbs - Vec3{0, 2, 0}) - diagonal) < tolerance);
    CHECK(std::abs(length(dqs - Vec3{0, 2, 0}) - 1.0f) < tolerance);
    CHECK(length(dqs - Vec3{diagonal, 2, -diagonal}) < tolerance);
    CHECK(length(frame.normal - directions.normal) < tolerance);
    CHECK(length(frame.tangent - Vec3{diagonal, 0, -diagonal}) < tolerance);
}

TEST_CASE("batch DQS skinning: antipodal joints and orthogonal pivot ties agree") {
    constexpr Vec3 point{1, 0, 0};
    for (const Quat q : {Quat{0, 0.6f, 0, 0.8f}, Quat{0, 1, 0, 0}}) {
        const auto origin = dual_quat_from_rigid(quat_identity, {});
        const auto moved = dual_quat_from_rigid(q, {3, 2, -1});
        const auto negate = [](Quat a) -> Quat { return {-a.x, -a.y, -a.z, -a.w}; };
        const DualQuat antipode{negate(moved.real), negate(moved.dual_m)};
        constexpr SkinInfluences weights{{2, 0, 1, 2}, {0, 0.25f, 0.25f, 0}};
        const std::array palette{origin, moved, moved};
        std::array flipped = palette;
        flipped[1] = antipode;
        Vec3 expected{}, actual{};
        skin_positions_dqs(palette, {&weights, 1}, {&point, 1}, {&expected, 1});
        skin_positions_dqs(flipped, {&weights, 1}, {&point, 1}, {&actual, 1});
        CHECK(actual == expected);
        // An unused first slot must not select a different hemisphere.
        flipped[2] = dual_quat_from_rigid({0, -0.8f, 0, 0.6f}, {});
        skin_positions_dqs(flipped, {&weights, 1}, {&point, 1}, {&actual, 1});
        CHECK(actual == expected);
    }
}

TEST_CASE("batch DQS skinning: zero passes through and tiny weights still rotate") {
    // This quaternion cycles x to y, y to z, z to x. Its product with the smallest
    // f32 weight rounds to zero in every component unless the blend widens.
    const std::array palette{dual_quat_from_rigid({0.5f, 0.5f, 0.5f, 0.5f}, {3, -2, 1})};
    const std::array<Vec3, 2> in{{{-0.0f, 1, 2}, {1, 0, 0}}};
    const std::array<SkinInfluences, 2> weights{
        SkinInfluences{{0, 0, 0, 0}, {0, -0.0f, 0, 0}},
        SkinInfluences{{0, 0, 0, 0}, {0, 0, 0, std::numeric_limits<f32>::denorm_min()}},
    };
    const std::array<SkinDirections, 2> dirs{{{{-0.0f, 1, 0}, {1, -0.0f, 0}},
                                             {{0, 1, 0}, {1, 0, 0}}}};
    std::array<Vec3, 2> out{};
    std::array<SkinDirections, 2> out_dirs{};
    skin_vertices_dqs(palette, weights, in, out, dirs, out_dirs);
    CHECK(bits(out[0]) == bits(in[0]));
    CHECK(bits(out_dirs[0]) == bits(dirs[0]));
    CHECK(out[1] == Vec3{3, -1, 1});
    CHECK(out_dirs[1].normal == Vec3{0, 0, 1});
    CHECK(out_dirs[1].tangent == Vec3{0, 1, 0});
}

TEST_CASE("batch DQS skinning: the dual sum rounds in slot order before normalization") {
    const std::array palette{
        dual_quat_from_rigid(quat_identity, {0x1p25f, 0, 0}),
        dual_quat_from_rigid(quat_identity, {1, 0, 0}),
        dual_quat_from_rigid(quat_identity, {-0x1p25f, 0, 0}),
        dual_quat_from_rigid(quat_identity, {1, 0, 0}),
    };
    constexpr SkinInfluences weights{{0, 1, 2, 3}, {1, 1, 1, 1}};
    constexpr Vec3 origin{};
    Vec3 out{};
    skin_positions_dqs(palette, {&weights, 1}, {&origin, 1}, {&out, 1});
    // The first 1 is rounded away and only the last survives, giving 1 / 4.
    CHECK(out == Vec3{0.25f, 0, 0});
}

TEST_CASE("batch DQS skinning: every tier and exact aliases preserve oracle bits") {
    test::MathRandom rng(14);
    std::array<DualQuat, 11> palette{};
    for (auto& joint : palette) {
        const Quat q = normalize(Quat{sample(rng), sample(rng), sample(rng), sample(rng)});
        joint = dual_quat_from_rigid(q, random_vec(rng));
    }
    palette[0] = dual_quat_from_rigid(quat_identity, {});
    palette[1] = dual_quat_from_rigid({0, -1, 0, 0}, random_vec(rng));
    const auto& scalar = *detail::batch_kernels(cpu::KernelTier::scalar);
    for (const usize count : counts) {
        CAPTURE(count);
        std::vector<Vec3> in(count), actual(count), expected(count);
        std::vector<SkinDirections> dirs(count), actual_dirs(count), expected_dirs(count);
        std::vector<SkinInfluences> weights(count);
        for (usize i = 0; i < count; ++i) {
            in[i] = random_vec(rng);
            dirs[i] = {random_vec(rng), random_vec(rng)};
            for (usize j = 0; j < 4; ++j) {
                weights[i].joints[j] = static_cast<u16>(rng.next_u32() % palette.size());
                weights[i].weights[j] = i % 6 == 0 || (i + j) % 5 == 0 ? 0 : rng.next_f32_unit();
            }
            if (i % 6 == 1) weights[i] = {{0, 1, 0, 1}, {0.5f, 0.5f, 0, 0}};
            if (i % 6 == 2) weights[i] = {{2, 3, 4, 5}, {0x1p-140f, 0x1p-141f, 0, 0}};
        }
        scalar.skin_dqs(palette.data(), weights.data(), in.data(), expected.data(), dirs.data(),
                        expected_dirs.data(), count);
        every_tier([&](const auto& k) {
            k.skin_dqs(palette.data(), weights.data(), in.data(), actual.data(), nullptr, nullptr,
                       count);
            check_bits(actual, expected);
            k.skin_dqs(palette.data(), weights.data(), in.data(), actual.data(), dirs.data(),
                       actual_dirs.data(), count);
            check_bits(actual, expected);
            check_bits(actual_dirs, expected_dirs);
        });
        actual = in;
        skin_positions_dqs(palette, weights, actual, actual);
        check_bits(actual, expected);
        actual_dirs = dirs;
        skin_vertices_dqs(palette, weights, in, actual, actual_dirs, actual_dirs);
        check_bits(actual, expected);
        check_bits(actual_dirs, expected_dirs);
        actual = in;
        skin_vertices_dqs(palette, weights, actual, actual, dirs, actual_dirs);
        check_bits(actual, expected);
        check_bits(actual_dirs, expected_dirs);
    }
}

#if defined(HX_POSIX)
TEST_CASE("batch transform: rejects invalid lengths and aliases") {
    CHECK(test::child_rejects([] { transform_points(matrix, {&input, 1}, std::span<Vec3>{}); }));
    CHECK(test::child_rejects([] {
        std::array<Vec3, 3> v{};
        transform_points(matrix, {v.data(), 2}, {v.data() + 1, 2});
    }));
    CHECK(test::child_rejects([] {
        f32 x = 0, y = 0, z = 0;
        transform_points(matrix, {{&x, 1}, {&y, 1}, {}}, {{&x, 1}, {&y, 1}, {&z, 1}});
    }));
    CHECK(test::child_rejects([] {
        f32 x = 0, y = 0, z = 0;
        transform_points(matrix, {{&x, 1}, {&y, 1}, {&z, 1}}, {{&y, 1}, {&x, 1}, {&z, 1}});
    }));
    CHECK(test::child_rejects([] {
        f32 x = 0, y = 0;
        transform_points(matrix, {{&x, 1}, {&x, 1}, {&x, 1}}, {{&y, 1}, {&y, 1}, {&y, 1}});
    }));
    CHECK(test::child_rejects([] {
        std::array<Mat3x4, 3> m{};
        compose_transforms({m.data(), 2}, {m.data(), 2}, {m.data() + 1, 2});
    }));
    CHECK(test::child_rejects([] {
        Mat4x4 m = mat4x4_identity;
        compose_transforms({}, {&m, 1}, {&m, 1});
    }));
}

TEST_CASE("batch skinning: rejects missing records and out-of-range indices even at zero weight") {
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        skin_positions({&matrix, 1}, {}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        const SkinInfluences bad{{0, 0, 0, 1}, {1, 0, 0, 0}};
        skin_positions({&matrix, 1}, {&bad, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        const SkinInfluences bad{{0, 0, 0, 0}, {1, 0, -0.5f, 0}};
        skin_positions({&matrix, 1}, {&bad, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        const SkinInfluences bad{{0, 0, 0, 0}, {1, 0, std::numeric_limits<f32>::quiet_NaN(), 0}};
        skin_positions({&matrix, 1}, {&bad, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        const SkinInfluences good{{0, 0, 0, 0}, {1, 0, 0, 0}};
        skin_vertices({&matrix, 1}, {&good, 1}, {&p, 1}, {&p, 1}, {}, {});
    }));
    CHECK(test::child_rejects([] {
        SkinDirections directions{{0, 1, 0}, {1, 0, 0}};
        const SkinInfluences good{{0, 0, 0, 0}, {1, 0, 0, 0}};
        skin_vertices({&matrix, 1}, {&good, 1}, {&input, 1}, {&directions.tangent, 1},
                      {&directions, 1}, {&directions, 1});
    }));
}

TEST_CASE("batch DQS skinning: rejects invalid joints, weights, lengths and overlap") {
    static constexpr std::array palette{DualQuat{quat_identity, {}}};
    static constexpr SkinInfluences good{{0, 0, 0, 0}, {1, 0, 0, 0}};
    CHECK(test::child_rejects([] {
        auto bad = good;
        bad.joints[3] = 1;
        Vec3 p = input;
        skin_positions_dqs(palette, {&bad, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        auto bad = good;
        bad.weights[2] = std::numeric_limits<f32>::quiet_NaN();
        Vec3 p = input;
        skin_positions_dqs(palette, {&bad, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        Vec3 p = input;
        skin_positions_dqs(palette, {}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        std::array<Vec3, 3> p{};
        const std::array weights{good, good};
        skin_positions_dqs(palette, weights, {p.data(), 2}, {p.data() + 1, 2});
    }));
    CHECK(test::child_rejects([] {
        SkinDirections frame{};
        skin_vertices_dqs(palette, {&good, 1}, {&input, 1}, {&frame.tangent, 1}, {&frame, 1},
                          {&frame, 1});
    }));
    CHECK(test::child_rejects([] { (void)dual_quat_from_rigid({0, 0, 0, 2}, {}); }));
    CHECK(test::child_rejects([] {
        const Mat3x4 scaled = mat3x4_from_trs({}, quat_identity, {2, 2, 2});
        (void)dual_quat_from_rigid(scaled);
    }));
}

TEST_CASE("batch DQS skinning: rejects non-finite palette real or dual parts") {
    MESSAGE("skin_dqs public dispatch tier: " <<
            std::string(tier_labels[static_cast<usize>(detail::batch_dispatch().tier)]));
    CHECK(test::child_rejects([] {
        static constexpr std::array palette{DualQuat{quat_identity, {}}, DualQuat{quat_identity, {}}};
        static constexpr SkinInfluences positive{{0, 1, 0, 0}, {0, 0.5f, 0, 0}};
        std::array bad = palette;
        bad[1].real.x = std::numeric_limits<f32>::quiet_NaN();
        Vec3 p = input;
        skin_positions_dqs(bad, {&positive, 1}, {&p, 1}, {&p, 1});
    }));
    CHECK(test::child_rejects([] {
        static constexpr std::array palette{DualQuat{quat_identity, {}}, DualQuat{quat_identity, {}}};
        static constexpr SkinInfluences positive{{0, 1, 0, 0}, {0, 0.5f, 0, 0}};
        std::array bad = palette;
        bad[1].dual_m.z = std::numeric_limits<f32>::quiet_NaN();
        Vec3 p = input;
        skin_positions_dqs(bad, {&positive, 1}, {&p, 1}, {&p, 1});
    }));
}
#endif

TEST_CASE("batch DQS skinning: dual_quat_from_rigid accepts orthonormal Mat3x4") {
    Mat3x4 rigid = mat3x4_from_rotation({0, 0.6f, 0, 0.8f});
    rigid.columns[3] = {1, 2, 3};
    const DualQuat q = dual_quat_from_rigid(rigid);
    CHECK(std::abs(dot(q.real, q.real) - 1.0f) < 1e-5f);
}
