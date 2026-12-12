#pragma once

#include "batch_kernels.h"
#include "transform_batch_kernels.h"

#include "cogitar/base/cpu.hpp"
#include "cogitar/math/geometry.hpp"

#include <span>

namespace hx::math::detail {

// The scalar classify code on raw planes, so the scalar tier is the function the SIMD tiers match.
[[nodiscard]] FrustumRelation classify_planes(std::span<const Plane, 6> planes,
                                              const Sphere& sphere) noexcept;
[[nodiscard]] FrustumRelation classify_planes(std::span<const Plane, 6> planes,
                                              const Aabb& box) noexcept;

struct BatchKernels {
    cpu::KernelTier tier;
    CogitarBatchF32* sin_f32;
    CogitarBatchF32* cos_f32;
    CogitarBatchF32* tan_f32;
    CogitarBatchF32* exp_f32;
    CogitarBatchF32* log_f32;
    CogitarBatchF64* sin_f64;
    CogitarBatchF64* cos_f64;
    CogitarBatchF64* tan_f64;
    CogitarBatchF64* exp_f64;
    CogitarBatchF64* log_f64;
    CogitarBatchF32* asin_f32;
    CogitarBatchF32* acos_f32;
    CogitarBatchF32* atan_f32;
    CogitarBatch2F32* atan2_f32;
    CogitarBatch2F32* pow_f32;
    CogitarBatchF64* asin_f64;
    CogitarBatchF64* acos_f64;
    CogitarBatchF64* atan_f64;
    CogitarBatch2F64* atan2_f64;
    CogitarBatch2F64* pow_f64;
    CogitarTransformSoa* transform_soa;
    CogitarTransformAos* transform_aos;
    CogitarCompose* compose_affine;
    CogitarCompose* compose_full;
    CogitarSkin* skin;
    CogitarSkin* skin_dqs;
    CogitarCullRelations* cull_sphere_relations;
    CogitarCullMask* cull_sphere_mask;
    CogitarCullRelations* cull_min_max_relations;
    CogitarCullMask* cull_min_max_mask;
    CogitarCullRelations* cull_centre_relations;
    CogitarCullMask* cull_centre_mask;
};

// Null when this build or this CPU cannot run the tier; lets tests and benchmarks compare tiers.
[[nodiscard]] const BatchKernels* batch_kernels(cpu::KernelTier tier) noexcept;

// The kernels the public functions use, chosen once.
[[nodiscard]] const BatchKernels& batch_dispatch() noexcept;

}
