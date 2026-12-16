#include "batch.hpp"

#include "cogitar/base/assert.hpp"
#include "cogitar/math/transcendental.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>

extern "C" {

float cogitar_scalar_sin_f32(float x) {
    return hx::math::strict_fallback::sin(x);
}
float cogitar_scalar_cos_f32(float x) {
    return hx::math::strict_fallback::cos(x);
}
float cogitar_scalar_tan_f32(float x) {
    return hx::math::strict_fallback::tan(x);
}
float cogitar_scalar_exp_f32(float x) {
    return hx::math::strict_fallback::exp(x);
}
float cogitar_scalar_log_f32(float x) {
    return hx::math::strict_fallback::log(x);
}
double cogitar_scalar_sin_f64(double x) {
    return hx::math::sin(x);
}
double cogitar_scalar_cos_f64(double x) {
    return hx::math::cos(x);
}
double cogitar_scalar_tan_f64(double x) {
    return hx::math::tan(x);
}
double cogitar_scalar_exp_f64(double x) {
    return hx::math::strict_fallback::exp(x);
}
double cogitar_scalar_log_f64(double x) {
    return hx::math::strict_fallback::log(x);
}
float cogitar_scalar_asin_f32(float x) {
    return hx::math::strict_fallback::asin(x);
}
float cogitar_scalar_acos_f32(float x) {
    return hx::math::strict_fallback::acos(x);
}
float cogitar_scalar_atan_f32(float x) {
    return hx::math::strict_fallback::atan(x);
}
float cogitar_scalar_atan2_f32(float y, float x) {
    return hx::math::strict_fallback::atan2(y, x);
}
float cogitar_scalar_pow_f32(float x, float y) {
    return hx::math::strict_fallback::pow(x, y);
}
double cogitar_scalar_asin_f64(double x) {
    return hx::math::asin(x);
}
double cogitar_scalar_acos_f64(double x) {
    return hx::math::acos(x);
}
double cogitar_scalar_atan_f64(double x) {
    return hx::math::atan(x);
}
double cogitar_scalar_atan2_f64(double y, double x) {
    return hx::math::atan2(y, x);
}
double cogitar_scalar_pow_f64(double x, double y) {
    return hx::math::pow(x, y);
}

}

namespace hx::math {
namespace detail {

cpu::KernelTier effective_kernel_tier() noexcept;

namespace {

template <float (*scalar)(float)>
void scalar_f32(const float* in, float* out, usize count) {
    for (usize i = 0; i < count; ++i) out[i] = scalar(in[i]);
}

template <double (*scalar)(double)>
void scalar_f64(const double* in, double* out, usize count) {
    for (usize i = 0; i < count; ++i) out[i] = scalar(in[i]);
}

template <class Float, Float (*scalar)(Float, Float)>
void scalar_pair(const Float* a, const Float* b, Float* out, usize count) {
    for (usize i = 0; i < count; ++i) out[i] = scalar(a[i], b[i]);
}

Sphere load_sphere(const float* const* in, usize i) noexcept {
    return {{in[0][i], in[1][i], in[2][i]}, in[3][i]};
}

Aabb load_min_max(const float* const* in, usize i) noexcept {
    return {{in[0][i], in[1][i], in[2][i]}, {in[3][i], in[4][i], in[5][i]}};
}

Aabb load_centre(const float* const* in, usize i) noexcept {
    const Vec3 centre_m{in[0][i], in[1][i], in[2][i]};
    const Vec3 extent_m{in[3][i], in[4][i], in[5][i]};
    return {centre_m - extent_m, centre_m + extent_m};
}

std::array<Plane, 6> unpack_planes(const float* planes) noexcept {
    std::array<Plane, 6> out;
    for (usize p = 0; p < out.size(); ++p) {
        out[p] = {{planes[4 * p], planes[4 * p + 1], planes[4 * p + 2]}, planes[4 * p + 3]};
    }
    return out;
}

// The scalar classify traps on such a box, so the batch reports it for the caller to trap.
bool is_valid(const Aabb& box) noexcept {
    return is_finite(box.min_m) && is_finite(box.max_m) && box.min_m.x <= box.max_m.x &&
           box.min_m.y <= box.max_m.y && box.min_m.z <= box.max_m.z;
}

template <class Bound, Bound (*load)(const float* const*, usize) noexcept, bool check>
int scalar_cull_relations(const float* planes, const float* const* in, u8* out, usize count) {
    const auto frustum = unpack_planes(planes);
    int invalid = 0;
    for (usize i = 0; i < count; ++i) {
        const Bound bound = load(in, i);
        if constexpr (check) invalid |= !is_valid(bound);
        out[i] = static_cast<u8>(classify_planes(frustum, bound));
    }
    return invalid;
}

template <class Bound, Bound (*load)(const float* const*, usize) noexcept, bool check>
int scalar_cull_mask(const float* planes, const float* const* in, u64* out, usize count) {
    const auto frustum = unpack_planes(planes);
    int invalid = 0;
    for (usize word = 0; word * 64 < count; ++word) {
        const usize end = std::min(count, word * 64 + 64);
        u64 bits = 0;
        for (usize i = word * 64; i < end; ++i) {
            const Bound bound = load(in, i);
            if constexpr (check) invalid |= !is_valid(bound);
            const bool visible = classify_planes(frustum, bound) != FrustumRelation::outside;
            bits |= static_cast<u64>(visible) << (i - word * 64);
        }
        out[word] = bits;
    }
    return invalid;
}

constexpr BatchKernels scalar_kernels{
    cpu::KernelTier::scalar,
    scalar_f32<cogitar_scalar_sin_f32>, scalar_f32<cogitar_scalar_cos_f32>,
    scalar_f32<cogitar_scalar_tan_f32>, scalar_f32<cogitar_scalar_exp_f32>,
    scalar_f32<cogitar_scalar_log_f32>, scalar_f64<cogitar_scalar_sin_f64>,
    scalar_f64<cogitar_scalar_cos_f64>, scalar_f64<cogitar_scalar_tan_f64>,
    scalar_f64<cogitar_scalar_exp_f64>, scalar_f64<cogitar_scalar_log_f64>,
    scalar_f32<cogitar_scalar_asin_f32>, scalar_f32<cogitar_scalar_acos_f32>,
    scalar_f32<cogitar_scalar_atan_f32>, scalar_pair<float, cogitar_scalar_atan2_f32>,
    scalar_pair<float, cogitar_scalar_pow_f32>, scalar_f64<cogitar_scalar_asin_f64>,
    scalar_f64<cogitar_scalar_acos_f64>, scalar_f64<cogitar_scalar_atan_f64>,
    scalar_pair<double, cogitar_scalar_atan2_f64>, scalar_pair<double, cogitar_scalar_pow_f64>,
    cogitar_scalar_transform_soa, cogitar_scalar_transform_aos,
    cogitar_scalar_compose_affine, cogitar_scalar_compose_full, cogitar_scalar_skin,
    cogitar_scalar_skin_dqs,
    scalar_cull_relations<Sphere, load_sphere, false>, scalar_cull_mask<Sphere, load_sphere, false>,
    scalar_cull_relations<Aabb, load_min_max, false>, scalar_cull_mask<Aabb, load_min_max, false>,
    scalar_cull_relations<Aabb, load_centre, true>, scalar_cull_mask<Aabb, load_centre, true>,
};

#define COGITAR_BATCH_TABLE(tier, prefix)                                                     \
    BatchKernels {                                                                            \
        tier, prefix##sin_f32, prefix##cos_f32, prefix##tan_f32, prefix##exp_f32,             \
            prefix##log_f32, prefix##sin_f64, prefix##cos_f64, prefix##tan_f64,               \
            prefix##exp_f64, prefix##log_f64, prefix##asin_f32, prefix##acos_f32,             \
            prefix##atan_f32, prefix##atan2_f32, prefix##pow_f32, prefix##asin_f64,           \
            prefix##acos_f64, prefix##atan_f64, prefix##atan2_f64, prefix##pow_f64,           \
            prefix##transform_soa, prefix##transform_aos, prefix##compose_affine,            \
            prefix##compose_full, prefix##skin, prefix##skin_dqs,                             \
            prefix##cull_sphere_relations, prefix##cull_sphere_mask,                          \
            prefix##cull_min_max_relations, prefix##cull_min_max_mask,                        \
            prefix##cull_centre_relations, prefix##cull_centre_mask                           \
    }

#if !defined(HX_SIMD_FORCE_SCALAR) && defined(HX_CPU_X86)
constexpr BatchKernels sse4_2_kernels = COGITAR_BATCH_TABLE(cpu::KernelTier::sse4_2, cogitar_batch_v2_);
constexpr BatchKernels avx2_kernels = COGITAR_BATCH_TABLE(cpu::KernelTier::avx2, cogitar_batch_v3_);
constexpr BatchKernels avx512_kernels = COGITAR_BATCH_TABLE(cpu::KernelTier::avx512, cogitar_batch_v4_);
#elif !defined(HX_SIMD_FORCE_SCALAR)
constexpr BatchKernels neon_kernels = COGITAR_BATCH_TABLE(cpu::KernelTier::neon, cogitar_batch_neon_);
#endif

const BatchKernels* compiled_kernels(cpu::KernelTier tier) noexcept {
    using enum cpu::KernelTier;
    switch (tier) {
    case scalar:
        return &scalar_kernels;
#if !defined(HX_SIMD_FORCE_SCALAR) && defined(HX_CPU_X86)
    case sse4_2:
        return &sse4_2_kernels;
    case avx2:
        return &avx2_kernels;
    case avx512:
        return &avx512_kernels;
#elif !defined(HX_SIMD_FORCE_SCALAR)
    case neon:
        return &neon_kernels;
#endif
    default:
        return nullptr;
    }
}

const BatchKernels& selected_kernels() noexcept {
    static const BatchKernels* const selected = [] {
        const BatchKernels* kernels = compiled_kernels(effective_kernel_tier());
        return kernels != nullptr ? kernels : &scalar_kernels;
    }();
    return *selected;
}

template <class T>
void check_spans(std::span<const T> in, std::span<T> out) noexcept {
    HX_CHECK(in.size() == out.size());
    const auto first_in = reinterpret_cast<std::uintptr_t>(in.data());
    const auto first_out = reinterpret_cast<std::uintptr_t>(out.data());
    const usize bytes = in.size_bytes();
    const bool same = first_in == first_out;
    const bool apart = first_in + bytes <= first_out || first_out + bytes <= first_in;
    // A shifted overlap would read lanes a previous block already overwrote.
    HX_CHECK(same || apart);
}

}

const BatchKernels* batch_kernels(cpu::KernelTier tier) noexcept {
    if (!cpu::kernel_tier_supported_on_host(tier)) return nullptr;
    return compiled_kernels(tier);
}

const BatchKernels& batch_dispatch() noexcept {
    return selected_kernels();
}

}

cpu::KernelTier batch_kernel_tier() noexcept {
    return detail::selected_kernels().tier;
}

#define COGITAR_BATCH_API(name)                                                        \
    void name(std::span<const f32> in, std::span<f32> out) noexcept {                  \
        detail::check_spans(in, out);                                                  \
        detail::selected_kernels().name##_f32(in.data(), out.data(), in.size());       \
    }                                                                                  \
    void name(std::span<const f64> in, std::span<f64> out) noexcept {                  \
        detail::check_spans(in, out);                                                  \
        detail::selected_kernels().name##_f64(in.data(), out.data(), in.size());       \
    }

COGITAR_BATCH_API(sin)
COGITAR_BATCH_API(cos)
COGITAR_BATCH_API(tan)
COGITAR_BATCH_API(exp)
COGITAR_BATCH_API(log)
COGITAR_BATCH_API(asin)
COGITAR_BATCH_API(acos)
COGITAR_BATCH_API(atan)

#define COGITAR_BATCH_PAIR_API(name, Float)                                                      \
    void name(std::span<const Float> y, std::span<const Float> x, std::span<Float> out) noexcept { \
        detail::check_spans(y, out);                                                             \
        detail::check_spans(x, out);                                                             \
        detail::selected_kernels().name##_##Float(y.data(), x.data(), out.data(), y.size());     \
    }

COGITAR_BATCH_PAIR_API(atan2, f32)
COGITAR_BATCH_PAIR_API(atan2, f64)

}
