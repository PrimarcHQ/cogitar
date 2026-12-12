#include "cogitar/math/transform_batch.hpp"

#include "batch.hpp"
#include "batch_spans.hpp"
#include "cogitar/base/assert.hpp"

#include <bit>
#include <cstddef>
#include <cstring>

namespace hx::math {
namespace {

struct AffineColumns {
    f32 values[12];
};

static_assert(sizeof(Vec3) == 3 * sizeof(f32) && sizeof(Mat4x4) == 16 * sizeof(f32));

Mat3x4 affine_part(const Mat4x4& matrix) noexcept {
    const auto xyz = [](Vec4 v) { return Vec3{v.x, v.y, v.z}; };
    return {{xyz(matrix.columns[0]), xyz(matrix.columns[1]), xyz(matrix.columns[2]),
             xyz(matrix.columns[3])}};
}

const Mat3x4& affine_part(const Mat3x4& matrix) noexcept {
    return matrix;
}

using detail::check_pair;
using detail::disjoint;

template <class Matrix>
void apply(const Matrix& matrix, bool point, const ConstVec3Soa& in, const Vec3Soa& out) noexcept {
    const std::span<const f32> source[]{in.x, in.y, in.z};
    const std::span<f32> target[]{out.x, out.y, out.z};
    for (usize axis = 0; axis < 3; ++axis) {
        HX_CHECK(source[axis].size() == in.x.size());
        check_pair(source[axis], target[axis]);
        for (usize other = 0; other < 3; ++other) {
            if (axis != other) HX_CHECK(disjoint(target[axis], source[other]));
            if (axis < other) HX_CHECK(disjoint(target[axis], target[other]));
        }
    }

    const auto m = std::bit_cast<AffineColumns>(affine_part(matrix));
    const f32* inputs[]{in.x.data(), in.y.data(), in.z.data()};
    f32* outputs[]{out.x.data(), out.y.data(), out.z.data()};
    detail::batch_dispatch().transform_soa(m.values, point, inputs, outputs, in.x.size());
}

template <class Matrix>
void apply(const Matrix& matrix, bool point, std::span<const Vec3> in,
           std::span<Vec3> out) noexcept {
    check_pair(in, out);
    const auto m = std::bit_cast<AffineColumns>(affine_part(matrix));
    detail::batch_dispatch().transform_aos(m.values, point, in.data(), out.data(), in.size());
}

Vec3 apply_scalar(const Mat3x4& m, bool point, Vec3 v) noexcept {
    return point ? transform_point(m, v) : transform_vector(m, v);
}

Mat3x4 unpack_affine(const f32* values) noexcept {
    Mat3x4 matrix;
    std::memcpy(&matrix, values, sizeof(matrix));
    return matrix;
}

}

void transform_points(const Mat3x4& matrix, const ConstVec3Soa& in, const Vec3Soa& out) noexcept {
    apply(matrix, true, in, out);
}

void transform_points(const Mat4x4& matrix, const ConstVec3Soa& in, const Vec3Soa& out) noexcept {
    apply(matrix, true, in, out);
}

void transform_vectors(const Mat3x4& matrix, const ConstVec3Soa& in, const Vec3Soa& out) noexcept {
    apply(matrix, false, in, out);
}

void transform_vectors(const Mat4x4& matrix, const ConstVec3Soa& in, const Vec3Soa& out) noexcept {
    apply(matrix, false, in, out);
}

void transform_points(const Mat3x4& matrix, std::span<const Vec3> in,
                      std::span<Vec3> out) noexcept {
    apply(matrix, true, in, out);
}

void transform_points(const Mat4x4& matrix, std::span<const Vec3> in,
                      std::span<Vec3> out) noexcept {
    apply(matrix, true, in, out);
}

void transform_vectors(const Mat3x4& matrix, std::span<const Vec3> in,
                       std::span<Vec3> out) noexcept {
    apply(matrix, false, in, out);
}

void transform_vectors(const Mat4x4& matrix, std::span<const Vec3> in,
                       std::span<Vec3> out) noexcept {
    apply(matrix, false, in, out);
}

void compose_transforms(std::span<const Mat3x4> parent, std::span<const Mat3x4> local,
                        std::span<Mat3x4> out) noexcept {
    check_pair(parent, out);
    check_pair(local, out);
    detail::batch_dispatch().compose_affine(parent.data(), local.data(), out.data(), out.size());
}

void compose_transforms(std::span<const Mat4x4> parent, std::span<const Mat4x4> local,
                        std::span<Mat4x4> out) noexcept {
    check_pair(parent, out);
    check_pair(local, out);
    detail::batch_dispatch().compose_full(parent.data(), local.data(), out.data(), out.size());
}

}

extern "C" {

void cogitar_scalar_transform_soa(const float* matrix, bool point, const float* const in[3],
                                  float* const out[3], std::size_t count) {
    using namespace hx::math;
    const Mat3x4 m = unpack_affine(matrix);
    for (std::size_t i = 0; i < count; ++i) {
        const Vec3 v = apply_scalar(m, point, {in[0][i], in[1][i], in[2][i]});
        out[0][i] = v.x;
        out[1][i] = v.y;
        out[2][i] = v.z;
    }
}

void cogitar_scalar_transform_aos(const float* matrix, bool point, const void* in, void* out,
                                  std::size_t count) {
    using namespace hx::math;
    const Mat3x4 m = unpack_affine(matrix);
    const auto* source = static_cast<const Vec3*>(in);
    auto* target = static_cast<Vec3*>(out);
    for (std::size_t i = 0; i < count; ++i)
        target[i] = apply_scalar(m, point, source[i]);
}

void cogitar_scalar_compose_affine(const void* parent, const void* local, void* out,
                                   std::size_t count) {
    using hx::math::Mat3x4;
    const auto* a = static_cast<const Mat3x4*>(parent);
    const auto* b = static_cast<const Mat3x4*>(local);
    auto* target = static_cast<Mat3x4*>(out);
    for (std::size_t i = 0; i < count; ++i)
        target[i] = a[i] * b[i];
}

void cogitar_scalar_compose_full(const void* parent, const void* local, void* out,
                                 std::size_t count) {
    using hx::math::Mat4x4;
    const auto* a = static_cast<const Mat4x4*>(parent);
    const auto* b = static_cast<const Mat4x4*>(local);
    auto* target = static_cast<Mat4x4*>(out);
    for (std::size_t i = 0; i < count; ++i) {
        target[i] = hx::math::detail::matrix_multiply_scalar(a[i], b[i]);
    }
}
}
