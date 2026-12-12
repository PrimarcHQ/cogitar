#include "cogitar/math/culling.hpp"

#include "batch.hpp"
#include "cogitar/base/assert.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>

namespace hx::math {
namespace {

using detail::BatchKernels;

// The kernels write the relation as its number.
static_assert(sizeof(FrustumRelation) == 1 && static_cast<u8>(FrustumRelation::outside) == 0 &&
              static_cast<u8>(FrustumRelation::intersecting) == 1 &&
              static_cast<u8>(FrustumRelation::inside) == 2);

enum class Form { sphere, min_max, centre_extent };

// A run of bounds as the kernels take them: four arrays for a sphere, six for a box.
struct View {
    Form form;
    std::array<const f32*, 6> in;
    usize count;
};

// A multiple of 64, so each chunk fills whole mask words.
constexpr usize soa_chunk = 4096;
// An interleaved chunk is gathered on the stack first, so it stays small.
constexpr usize aos_chunk = 512;
static_assert(soa_chunk % 64 == 0 && aos_chunk % 64 == 0);

template <usize N>
usize common_size(const std::array<std::span<const f32>, N>& arrays) noexcept {
    for (const auto& array : arrays) HX_CHECK(array.size() == arrays[0].size());
    return arrays[0].size();
}

std::array<std::span<const f32>, 4> arrays_of(const SphereSoa& b) noexcept {
    return {b.centre_x_m, b.centre_y_m, b.centre_z_m, b.radius_m};
}

std::array<std::span<const f32>, 6> arrays_of(const AabbMinMaxSoa& b) noexcept {
    return {b.min_x_m, b.min_y_m, b.min_z_m, b.max_x_m, b.max_y_m, b.max_z_m};
}

std::array<std::span<const f32>, 6> arrays_of(const AabbCentreExtentSoa& b) noexcept {
    return {b.centre_x_m, b.centre_y_m, b.centre_z_m, b.extent_x_m, b.extent_y_m, b.extent_z_m};
}

constexpr Form form_of(const SphereSoa*) noexcept { return Form::sphere; }
constexpr Form form_of(const AabbMinMaxSoa*) noexcept { return Form::min_max; }
constexpr Form form_of(const AabbCentreExtentSoa*) noexcept { return Form::centre_extent; }

template <class Soa>
usize count_of(const Soa& bounds) noexcept {
    return common_size(arrays_of(bounds));
}
usize count_of(std::span<const Sphere> bounds) noexcept { return bounds.size(); }
usize count_of(std::span<const Aabb> bounds) noexcept { return bounds.size(); }

template <class Soa, class Fn>
void for_each_chunk(const Soa& bounds, Fn&& fn) {
    const auto arrays = arrays_of(bounds);
    const usize count = common_size(arrays);
    for (usize start = 0; start < count; start += soa_chunk) {
        View view{form_of(&bounds), {}, std::min(soa_chunk, count - start)};
        for (usize k = 0; k < arrays.size(); ++k) view.in[k] = arrays[k].data() + start;
        fn(start, view);
    }
}

template <class Fn>
void for_each_chunk(std::span<const Sphere> spheres, Fn&& fn) {
    std::array<std::array<f32, aos_chunk>, 4> gathered;
    for (usize start = 0; start < spheres.size(); start += aos_chunk) {
        const usize count = std::min(aos_chunk, spheres.size() - start);
        for (usize i = 0; i < count; ++i) {
            const Sphere& s = spheres[start + i];
            gathered[0][i] = s.centre_m.x;
            gathered[1][i] = s.centre_m.y;
            gathered[2][i] = s.centre_m.z;
            gathered[3][i] = s.radius_m;
        }
        fn(start, View{Form::sphere,
                       {gathered[0].data(), gathered[1].data(), gathered[2].data(),
                        gathered[3].data(), nullptr, nullptr},
                       count});
    }
}

template <class Fn>
void for_each_chunk(std::span<const Aabb> boxes, Fn&& fn) {
    std::array<std::array<f32, aos_chunk>, 6> gathered;
    for (usize start = 0; start < boxes.size(); start += aos_chunk) {
        const usize count = std::min(aos_chunk, boxes.size() - start);
        for (usize i = 0; i < count; ++i) {
            const Aabb& b = boxes[start + i];
            gathered[0][i] = b.min_m.x;
            gathered[1][i] = b.min_m.y;
            gathered[2][i] = b.min_m.z;
            gathered[3][i] = b.max_m.x;
            gathered[4][i] = b.max_m.y;
            gathered[5][i] = b.max_m.z;
        }
        fn(start, View{Form::min_max,
                       {gathered[0].data(), gathered[1].data(), gathered[2].data(),
                        gathered[3].data(), gathered[4].data(), gathered[5].data()},
                       count});
    }
}

CogitarCullRelations* relations_kernel(const BatchKernels& kernels, Form form) noexcept {
    switch (form) {
    case Form::sphere:
        return kernels.cull_sphere_relations;
    case Form::min_max:
        return kernels.cull_min_max_relations;
    case Form::centre_extent:
        return kernels.cull_centre_relations;
    }
    HX_UNREACHABLE();
}

CogitarCullMask* mask_kernel(const BatchKernels& kernels, Form form) noexcept {
    switch (form) {
    case Form::sphere:
        return kernels.cull_sphere_mask;
    case Form::min_max:
        return kernels.cull_min_max_mask;
    case Form::centre_extent:
        return kernels.cull_centre_mask;
    }
    HX_UNREACHABLE();
}

// Normal x, y, z and the distance of each plane, in a real float array the kernels can index.
std::array<f32, 24> pack_planes(const Frustum& frustum) noexcept {
    std::array<f32, 24> out;
    for (usize p = 0; p < 6; ++p) {
        const Plane& plane = frustum.planes()[p];
        out[4 * p] = plane.normal.x;
        out[4 * p + 1] = plane.normal.y;
        out[4 * p + 2] = plane.normal.z;
        out[4 * p + 3] = plane.distance_m;
    }
    return out;
}

template <class Bounds>
void classify_impl(const Frustum& frustum, const Bounds& bounds,
                   std::span<FrustumRelation> out) noexcept {
    HX_CHECK(out.size() == count_of(bounds));
    const BatchKernels& kernels = detail::batch_dispatch();
    const std::array<f32, 24> planes = pack_planes(frustum);
    u8* bytes = reinterpret_cast<u8*>(out.data());
    for_each_chunk(bounds, [&](usize start, const View& view) {
        const int invalid = relations_kernel(kernels, view.form)(
            planes.data(), view.in.data(), bytes + start, view.count);
        HX_CHECK(invalid == 0);
    });
}

template <class Bounds>
void mask_impl(const Frustum& frustum, const Bounds& bounds, std::span<u64> mask) noexcept {
    HX_CHECK(mask.size() == (count_of(bounds) + 63) / 64);
    const BatchKernels& kernels = detail::batch_dispatch();
    const std::array<f32, 24> planes = pack_planes(frustum);
    for_each_chunk(bounds, [&](usize start, const View& view) {
        const int invalid = mask_kernel(kernels, view.form)(
            planes.data(), view.in.data(), mask.data() + start / 64, view.count);
        HX_CHECK(invalid == 0);
    });
}

template <class Bounds>
usize indices_impl(const Frustum& frustum, const Bounds& bounds, std::span<u32> indices) noexcept {
    const usize count = count_of(bounds);
    HX_CHECK(indices.size() >= count);
    HX_CHECK(count <= std::numeric_limits<u32>::max());
    const BatchKernels& kernels = detail::batch_dispatch();
    const std::array<f32, 24> planes = pack_planes(frustum);
    usize written = 0;
    for_each_chunk(bounds, [&](usize start, const View& view) {
        std::array<u64, soa_chunk / 64> words;
        const int invalid = mask_kernel(kernels, view.form)(planes.data(), view.in.data(),
                                                            words.data(), view.count);
        HX_CHECK(invalid == 0);
        for (usize word = 0; word < (view.count + 63) / 64; ++word) {
            const usize base = start + word * 64;
            for (u64 bits = words[word]; bits != 0; bits &= bits - 1) {
                indices[written++] = static_cast<u32>(base + static_cast<usize>(std::countr_zero(bits)));
            }
        }
    });
    return written;
}

}

#define COGITAR_CULL_API(Bounds)                                                              \
    void classify(const Frustum& frustum, Bounds bounds,                                      \
                  std::span<FrustumRelation> out) noexcept {                                  \
        classify_impl(frustum, bounds, out);                                                  \
    }                                                                                         \
    void visible_mask(const Frustum& frustum, Bounds bounds, std::span<u64> mask) noexcept {  \
        mask_impl(frustum, bounds, mask);                                                     \
    }                                                                                         \
    usize visible_indices(const Frustum& frustum, Bounds bounds,                              \
                          std::span<u32> indices) noexcept {                                  \
        return indices_impl(frustum, bounds, indices);                                        \
    }

COGITAR_CULL_API(const SphereSoa&)
COGITAR_CULL_API(const AabbMinMaxSoa&)
COGITAR_CULL_API(const AabbCentreExtentSoa&)
COGITAR_CULL_API(std::span<const Sphere>)
COGITAR_CULL_API(std::span<const Aabb>)

}
