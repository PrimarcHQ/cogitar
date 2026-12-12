#include "cogitar/math/skinning_batch.hpp"

#include "batch.hpp"
#include "batch_spans.hpp"
#include "cogitar/base/assert.hpp"
#include "cogitar/math/quatd.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace hx::math {
namespace {

static_assert(offsetof(SkinInfluences, weights) == 4 * sizeof(u16));
static_assert(sizeof(SkinInfluences) == 4 * (sizeof(u16) + sizeof(f32)));
static_assert(sizeof(SkinDirections) == 2 * sizeof(Vec3));
static_assert(offsetof(DualQuat, dual_m) == sizeof(Quat));
static_assert(sizeof(DualQuat) == 2 * sizeof(Quat));

template <class Joint>
void check_skin(std::span<const Joint> palette, std::span<const SkinInfluences> influences,
                std::span<const Vec3> in, std::span<Vec3> out) noexcept {
    detail::check_pair(in, out);
    HX_CHECK(influences.size() == in.size());
    HX_CHECK(detail::disjoint(palette, out));
    HX_CHECK(detail::disjoint(influences, out));
    for (const SkinInfluences& vertex : influences) {
        for (usize slot = 0; slot < 4; ++slot) {
            HX_CHECK(vertex.joints[slot] < palette.size());
            HX_CHECK(vertex.weights[slot] >= 0.0f);
            HX_CHECK(vertex.weights[slot] <= 1.0f);
        }
    }
}

void check_dqs_palette(std::span<const DualQuat> palette) noexcept {
    // Always-on HX_CHECK once per call before dispatch, like joint indices and weights; every tier
    // sees the same trap at the public entry points.
    for (const DualQuat& joint : palette)
        HX_CHECK(is_finite(joint.real) && is_finite(joint.dual_m));
}

template <class Joint>
void check_skin_vertices(std::span<const Joint> palette, std::span<const SkinInfluences> influences,
                         std::span<const Vec3> positions_m, std::span<Vec3> out_m,
                         std::span<const SkinDirections> directions,
                         std::span<SkinDirections> out_directions) noexcept {
    check_skin(palette, influences, positions_m, out_m);
    detail::check_pair(directions, out_directions);
    HX_CHECK(directions.size() == positions_m.size());
    HX_CHECK(detail::disjoint(directions, out_m));
    HX_CHECK(detail::disjoint(out_directions, out_m));
    HX_CHECK(detail::disjoint(positions_m, out_directions));
    HX_CHECK(detail::disjoint(palette, out_directions));
    HX_CHECK(detail::disjoint(influences, out_directions));
}

bool first_component_negative(Quat q) noexcept {
    if (q.x != 0) return q.x < 0;
    if (q.y != 0) return q.y < 0;
    if (q.z != 0) return q.z < 0;
    return q.w < 0;
}

f32 signed_weight(Quat pivot, Quat rotation, f32 weight) noexcept {
    const f32 alignment = dot(pivot, rotation);
    return alignment < 0 || (alignment == 0 && first_component_negative(pivot) !=
                                                   first_component_negative(rotation))
               ? -weight
               : weight;
}

template <class Q, class Float>
Q weighted_sum(const DualQuat* palette, const SkinInfluences& vertex, const f32 (&factors)[4],
               Quat DualQuat::*half) noexcept {
    const auto term = [&](usize slot) {
        const Quat q = palette[vertex.joints[slot]].*half;
        const Float w = static_cast<Float>(factors[slot]);
        return Q{static_cast<Float>(q.x) * w, static_cast<Float>(q.y) * w,
                 static_cast<Float>(q.z) * w, static_cast<Float>(q.w) * w};
    };
    Q sum = term(0);
    for (usize slot = 1; slot < 4; ++slot) {
        const Q q = term(slot);
        sum = {sum.x + q.x, sum.y + q.y, sum.z + q.z, sum.w + q.w};
    }
    return sum;
}

bool blend_dqs_wide(const DualQuat* palette, const SkinInfluences& vertex,
                    const f32 (&factors)[4], DualQuat& result) noexcept {
    const Quatd real = weighted_sum<Quatd, f64>(palette, vertex, factors, &DualQuat::real);
    const f64 norm_squared = dot(real, real);
    if (norm_squared == 0) return false;
    const Quatd dual = weighted_sum<Quatd, f64>(palette, vertex, factors, &DualQuat::dual_m);
    const f64 scale = 1.0 / std::sqrt(norm_squared);
    const auto narrow = [scale](const Quatd& q) -> Quat {
        return {static_cast<f32>(q.x * scale), static_cast<f32>(q.y * scale),
                static_cast<f32>(q.z * scale), static_cast<f32>(q.w * scale)};
    };
    result = {narrow(real), narrow(dual)};
    return true;
}

bool blend_dqs(const DualQuat* palette, const SkinInfluences& vertex, DualQuat& result) noexcept {
    usize pivot_slot = 0;
    while (pivot_slot < 4 && vertex.weights[pivot_slot] == 0) ++pivot_slot;
    if (pivot_slot == 4) return false;
    const Quat pivot = palette[vertex.joints[pivot_slot]].real;
    f32 factors[4];
    for (usize slot = 0; slot < 4; ++slot)
        factors[slot] = signed_weight(pivot, palette[vertex.joints[slot]].real, vertex.weights[slot]);
    const Quat real = weighted_sum<Quat, f32>(palette, vertex, factors, &DualQuat::real);
    const f32 norm_squared = dot(real, real);
    if (norm_squared < std::numeric_limits<f32>::min())
        return blend_dqs_wide(palette, vertex, factors, result);
    const Quat dual = weighted_sum<Quat, f32>(palette, vertex, factors, &DualQuat::dual_m);
    const f32 scale = 1.0f / std::sqrt(norm_squared);
    result = {{real.x * scale, real.y * scale, real.z * scale, real.w * scale},
              {dual.x * scale, dual.y * scale, dual.z * scale, dual.w * scale}};
    return true;
}

}

void skin_positions(std::span<const Mat3x4> palette, std::span<const SkinInfluences> influences,
                    std::span<const Vec3> positions_m, std::span<Vec3> out_m) noexcept {
    check_skin(palette, influences, positions_m, out_m);
    detail::batch_dispatch().skin(palette.data(), influences.data(), positions_m.data(),
                                  out_m.data(), nullptr, nullptr, positions_m.size());
}

void skin_vertices(std::span<const Mat3x4> palette, std::span<const SkinInfluences> influences,
                   std::span<const Vec3> positions_m, std::span<Vec3> out_m,
                   std::span<const SkinDirections> directions,
                   std::span<SkinDirections> out_directions) noexcept {
    check_skin_vertices(palette, influences, positions_m, out_m, directions, out_directions);
    detail::batch_dispatch().skin(palette.data(), influences.data(), positions_m.data(),
                                  out_m.data(), directions.data(), out_directions.data(),
                                  positions_m.size());
}

DualQuat dual_quat_from_rigid(Quat unit_rotation, Vec3 translation_m) noexcept {
    HX_CHECK(std::abs(dot(unit_rotation, unit_rotation) - 1.0f) <= unit_quat_tolerance);
    HX_CHECK(is_finite(translation_m));
    const Vec3 half_m = translation_m * 0.5f;
    return {unit_rotation, Quat{half_m.x, half_m.y, half_m.z, 0.0f} * unit_rotation};
}

DualQuat dual_quat_from_rigid(const Mat3x4& rigid) noexcept {
    const Vec3& c0 = rigid.columns[0];
    const Vec3& c1 = rigid.columns[1];
    const Vec3& c2 = rigid.columns[2];
    // Same bounds as quat_from_mat3x4: mat3x4_from_rotation can slip this far on near-unit axes.
    HX_CHECK(is_finite(c0) && is_finite(c1) && is_finite(c2) && is_finite(rigid.columns[3]));
    HX_CHECK(detail::abs_f32(length(c0) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_CHECK(detail::abs_f32(length(c1) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_CHECK(detail::abs_f32(length(c2) - 1.0f) <= mat3x4_from_rotation_column_slop);
    HX_CHECK(detail::abs_f32(dot(c0, c1)) <= unit_axis_tolerance);
    HX_CHECK(detail::abs_f32(dot(c0, c2)) <= unit_axis_tolerance);
    HX_CHECK(detail::abs_f32(dot(c1, c2)) <= unit_axis_tolerance);
    HX_CHECK(detail::abs_f32(dot(c0, cross(c1, c2)) - 1.0f) <= mat3x4_from_rotation_column_slop);
    return dual_quat_from_rigid(quat_from_mat3x4(rigid), rigid.columns[3]);
}

void skin_positions_dqs(std::span<const DualQuat> palette,
                        std::span<const SkinInfluences> influences,
                        std::span<const Vec3> positions_m, std::span<Vec3> out_m) noexcept {
    check_skin(palette, influences, positions_m, out_m);
    check_dqs_palette(palette);
    detail::batch_dispatch().skin_dqs(palette.data(), influences.data(), positions_m.data(),
                                      out_m.data(), nullptr, nullptr, positions_m.size());
}

void skin_vertices_dqs(std::span<const DualQuat> palette,
                       std::span<const SkinInfluences> influences,
                       std::span<const Vec3> positions_m, std::span<Vec3> out_m,
                       std::span<const SkinDirections> directions,
                       std::span<SkinDirections> out_directions) noexcept {
    check_skin_vertices(palette, influences, positions_m, out_m, directions, out_directions);
    check_dqs_palette(palette);
    detail::batch_dispatch().skin_dqs(palette.data(), influences.data(), positions_m.data(),
                                      out_m.data(), directions.data(), out_directions.data(),
                                      positions_m.size());
}

}

extern "C" void cogitar_scalar_skin(const void* palette, const void* influences, const void* in,
                                    void* out, const void* directions, void* out_directions,
                                    std::size_t count) {
    using namespace hx::math;
    const auto* matrices = static_cast<const Mat3x4*>(palette);
    const auto* weights = static_cast<const SkinInfluences*>(influences);
    const auto* positions = static_cast<const Vec3*>(in);
    auto* target = static_cast<Vec3*>(out);
    const auto* frames = static_cast<const SkinDirections*>(directions);
    auto* target_frames = static_cast<SkinDirections*>(out_directions);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& vertex = weights[i];
        Mat3x4 blended;
        for (std::size_t col = 0; col < 4; ++col) {
            blended.columns[col] = matrices[vertex.joints[0]].columns[col] * vertex.weights[0];
            for (std::size_t slot = 1; slot < 4; ++slot) {
                blended.columns[col] =
                    blended.columns[col] +
                    matrices[vertex.joints[slot]].columns[col] * vertex.weights[slot];
            }
        }
        target[i] = transform_point(blended, positions[i]);
        if (frames != nullptr) {
            target_frames[i] = {transform_vector(blended, frames[i].normal),
                                transform_vector(blended, frames[i].tangent)};
        }
    }
}

extern "C" void cogitar_scalar_skin_dqs(const void* palette, const void* influences, const void* in,
                                        void* out, const void* directions, void* out_directions,
                                        std::size_t count) {
    using namespace hx::math;
    const auto* joints = static_cast<const DualQuat*>(palette);
    const auto* weights = static_cast<const SkinInfluences*>(influences);
    const auto* positions = static_cast<const Vec3*>(in);
    auto* target = static_cast<Vec3*>(out);
    const auto* frames = static_cast<const SkinDirections*>(directions);
    auto* target_frames = static_cast<SkinDirections*>(out_directions);
    for (std::size_t i = 0; i < count; ++i) {
        DualQuat q;
        if (!blend_dqs(joints, weights[i], q)) {
            target[i] = positions[i];
            if (frames != nullptr) target_frames[i] = frames[i];
            continue;
        }
        const Vec3 r{q.real.x, q.real.y, q.real.z};
        const Vec3 d{q.dual_m.x, q.dual_m.y, q.dual_m.z};
        const Vec3 translation_m =
            (d * q.real.w - r * q.dual_m.w + cross(r, d)) * 2.0f;
        target[i] = rotate(q.real, positions[i]) + translation_m;
        if (frames != nullptr) {
            target_frames[i] = {rotate(q.real, frames[i].normal), rotate(q.real, frames[i].tangent)};
        }
    }
}
