// Keep the layouts and tiers on the same scenes so each uses identical scalar reference results.
#include "base/cpu/tier.hpp"
#include "batch_tiers.hpp"
#include "cogitar/math/culling.hpp"
#include "cogitar/math/obb.hpp"
#include "cogitar/math/projection.hpp"
#include "cogitar/math/vecd.hpp"
#include "hx/test/child.hpp"
#include "hx/test/test.hpp"
#include "sample_random.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace hx;
using namespace hx::math;
using hx::math::detail::BatchKernels;
using hx::test::tiers_under_test;

constexpr f32 f32_max = std::numeric_limits<f32>::max();
constexpr u8 guard_byte = 0x5a;
constexpr u64 guard_word = 0x5a5a5a5a5a5a5a5aull;
constexpr usize guard = 4;

// COGITAR_SWEEP_SCALE shrinks the large scenes for emulated runs, as in the batch tests.
usize scaled(usize full) {
    const char* text = std::getenv("COGITAR_SWEEP_SCALE");
    if (text == nullptr || text[0] == '\0') return full;
    const f64 scale = std::strtod(text, nullptr);
    REQUIRE(scale > 0.0);
    REQUIRE(scale <= 1.0);
    return std::max<usize>(static_cast<usize>(static_cast<f64>(full) * scale), 20'000);
}

struct Camera {
    std::string name;
    Frustum frustum;
    usize max_count;
};

Frustum frustum_of(const Mat4x4& clip_from_world, ClipConvention convention) {
    const auto frustum = Frustum::from_view_projection(clip_from_world, convention);
    REQUIRE(frustum.has_value());
    return *frustum;
}

// Both clip conventions, finite and infinite far planes, orthographic and off-axis.
std::vector<Camera> cameras() {
    const Mat4x4 view = look_at({2, 3, 4}, {-10, 1, -30}, {0, 1, 0});
    std::vector<Camera> out;
    for (const auto convention : {ClipConvention::vulkan, ClipConvention::metal}) {
        const std::string tag = convention == ClipConvention::vulkan ? "vulkan " : "metal ";
        const auto add = [&](const char* name, const Mat4x4& projection, usize max_count) {
            out.push_back({tag + name, frustum_of(projection * view, convention), max_count});
        };
        add("perspective", perspective_reversed_z(1.0f, 1.6f, 0.1f, 300.0f, convention),
            1'000'000);
        add("infinite", perspective_reversed_z_infinite(1.2f, 1.0f, 0.5f, convention), 100'000);
        add("orthographic", orthographic_reversed_z(60.0f, 40.0f, 0.1f, 200.0f, convention),
            100'000);
        add("off-axis", perspective_off_axis_reversed_z(-1, 3, -2, 6, 2, 250, convention),
            100'000);
    }
    return out;
}

// One object per index in each of three forms. The boxes have their own min and max, and a
// separate centre and extent, which need not describe the same box.
struct Scene {
    std::vector<Sphere> spheres;
    std::vector<Aabb> boxes;
    std::vector<Vec3> centres, extents;

    usize size() const { return spheres.size(); }

    void add_sphere(Vec3 centre_m, f32 radius_m) { spheres.push_back({centre_m, radius_m}); }

    void add_box(Vec3 centre_m, Vec3 extent_m) {
        boxes.push_back({centre_m - extent_m, centre_m + extent_m});
        centres.push_back(centre_m);
        extents.push_back(extent_m);
    }

    // The centre form is the midpoint, halved so a box spanning the f32 range does not overflow.
    void add_corners(Vec3 min_m, Vec3 max_m) {
        boxes.push_back({min_m, max_m});
        centres.push_back({min_m.x * 0.5f + max_m.x * 0.5f, min_m.y * 0.5f + max_m.y * 0.5f,
                           min_m.z * 0.5f + max_m.z * 0.5f});
        extents.push_back({max_m.x * 0.5f - min_m.x * 0.5f, max_m.y * 0.5f - min_m.y * 0.5f,
                           max_m.z * 0.5f - min_m.z * 0.5f});
    }
};

// Pads the sphere list with a box per sphere when the lists differ in length.
void balance(Scene& scene) {
    test::MathRandom random(0xba1a);
    while (scene.boxes.size() < scene.spheres.size()) {
        scene.add_box({random.next_f32_unit(), 0, 0}, {1, 1, 1});
    }
    while (scene.spheres.size() < scene.boxes.size()) scene.add_sphere({0, 0, 0}, 1);
}

f32 uniform(test::MathRandom& random, f32 low, f32 high) {
    return low + (high - low) * random.next_f32_unit();
}

Scene random_scene(usize count, u32 seed) {
    test::MathRandom random(seed);
    Scene scene;
    scene.spheres.reserve(count);
    for (usize i = 0; i < count; ++i) {
        const f32 skew = random.next_f32_unit();
        const f32 size = 0.01f + 40.0f * skew * skew * skew;
        const Vec3 centre{uniform(random, -300, 300), uniform(random, -300, 300),
                          uniform(random, -300, 300)};
        scene.add_sphere(centre, size);
        const Vec3 extent{size * random.next_f32_unit(), size * random.next_f32_unit(),
                          size * random.next_f32_unit()};
        scene.add_box({uniform(random, -300, 300), uniform(random, -300, 300),
                       uniform(random, -300, 300)},
                      extent);
    }
    return scene;
}

f32 nudge(f32 value, int ulps) {
    for (; ulps > 0; --ulps) value = std::nextafter(value, f32_max);
    for (; ulps < 0; ++ulps) value = std::nextafter(value, -f32_max);
    return value;
}

// A point on face p, inside the other faces, so a bound placed on it can touch the frustum.
bool face_point(const Frustum& frustum, usize p, test::MathRandom& random, Vec3d& point) {
    const Plane& plane = frustum.planes()[p];
    if (!std::isfinite(plane.distance_m)) return false;
    const Vec3d normal = widen(plane.normal);
    for (int attempt = 0; attempt < 4000; ++attempt) {
        const Vec3d t{static_cast<f64>(uniform(random, -200, 200)),
                      static_cast<f64>(uniform(random, -200, 200)),
                      static_cast<f64>(uniform(random, -200, 200))};
        const f64 off = dot(normal, t) + static_cast<f64>(plane.distance_m);
        const Vec3d q = t - normal * off;
        bool inside_others = true;
        for (usize j = 0; j < 6; ++j) {
            if (j == p) continue;
            const Plane& other = frustum.planes()[j];
            inside_others &= dot(widen(other.normal), q) + static_cast<f64>(other.distance_m) >= 0.0;
        }
        if (inside_others) {
            point = q;
            return true;
        }
    }
    return false;
}

Vec3 nudged(Vec3d point, test::MathRandom& random) {
    const auto jitter = [&] { return static_cast<int>(random.next_u32() % 5) - 2; };
    return {nudge(static_cast<f32>(point.x), jitter()), nudge(static_cast<f32>(point.y), jitter()),
            nudge(static_cast<f32>(point.z), jitter())};
}

// Spheres and boxes that touch each face within a few ulps, from either side, including
// zero radii, zero-size boxes, and planes through a box's near or far corner.
Scene boundary_scene(const Frustum& frustum, usize per_face, u32 seed) {
    test::MathRandom random(seed);
    Scene scene;
    for (usize p = 0; p < 6; ++p) {
        for (usize i = 0; i < per_face; ++i) {
            Vec3d point;
            if (!face_point(frustum, p, random, point)) break;
            const Plane& plane = frustum.planes()[p];
            const Vec3d normal = widen(plane.normal);
            const f32 radius = i % 4 == 0 ? 0.0f : uniform(random, 0.0f, 3.0f);
            const f64 side = i % 2 == 0 ? 1.0 : -1.0;
            scene.add_sphere(nudged(point + normal * (side * static_cast<f64>(radius)), random),
                             radius);

            const Vec3 corner = nudged(point, random);
            const bool zero = i % 5 == 0;
            const Vec3 size{zero ? 0.0f : uniform(random, 0.0f, 4.0f),
                            zero ? 0.0f : uniform(random, 0.0f, 4.0f),
                            zero ? 0.0f : uniform(random, 0.0f, 4.0f)};
            // The corner nearest the plane's normal, or the farthest from it.
            const bool near_corner = i % 3 != 0;
            const auto pick = [&](f32 normal_axis, f32 c, f32 s) {
                const bool high_side = (normal_axis >= 0.0f) == near_corner;
                return high_side ? std::pair{c - s, c} : std::pair{c, c + s};
            };
            const auto x = pick(plane.normal.x, corner.x, size.x);
            const auto y = pick(plane.normal.y, corner.y, size.y);
            const auto z = pick(plane.normal.z, corner.z, size.z);
            scene.add_corners({x.first, y.first, z.first}, {x.second, y.second, z.second});
        }
    }
    balance(scene);
    return scene;
}

// Finite extremes of the f32 range, which the f64 arithmetic must carry without overflow.
Scene extreme_scene() {
    constexpr f32 big = 3.0e38f;
    constexpr f32 tiny = 1.0e-45f;
    Scene scene;
    for (const Vec3 centre : {Vec3{0, 0, 0}, Vec3{big, 0, 0}, Vec3{-big, -big, -big},
                              Vec3{big, big, big}, Vec3{1e30f, -1e30f, 5}, Vec3{tiny, tiny, tiny},
                              Vec3{-5, 0, -20}}) {
        for (const f32 radius : {0.0f, tiny, 1.0f, 1e30f, big}) scene.add_sphere(centre, radius);
    }
    scene.add_corners({-big, -big, -big}, {big, big, big});
    scene.add_corners({-1e30f, -1, -1}, {1e30f, 1, 1});
    scene.add_corners({big, big, big}, {big, big, big});
    scene.add_corners({-big, 0, 0}, {big, 0, 0});
    scene.add_corners({0, 0, 0}, {0, 0, 0});
    scene.add_corners({tiny, tiny, tiny}, {tiny, tiny, tiny});
    scene.add_corners({-big, -big, -big}, {-big, -big, -big});
    scene.add_corners({-1, -1, -30}, {1, 1, -10});
    scene.add_box({0, 0, 0}, {0, 0, 0});
    scene.add_box({-5, 0, -20}, {big, 0, 0});
    scene.add_box({big / 2, -big / 2, 0}, {big / 2, big / 2, tiny});
    balance(scene);
    return scene;
}

std::array<f32, 24> pack_planes(const Frustum& frustum) {
    std::array<f32, 24> out{};
    for (usize p = 0; p < 6; ++p) {
        const Plane& plane = frustum.planes()[p];
        out[4 * p] = plane.normal.x;
        out[4 * p + 1] = plane.normal.y;
        out[4 * p + 2] = plane.normal.z;
        out[4 * p + 3] = plane.distance_m;
    }
    return out;
}

struct Soa {
    std::array<std::vector<f32>, 4> sphere;
    std::array<std::vector<f32>, 6> min_max;
    std::array<std::vector<f32>, 6> centre;
};

Soa soa_of(const Scene& scene) {
    Soa soa;
    for (auto& array : soa.sphere) array.reserve(scene.size());
    for (auto& array : soa.min_max) array.reserve(scene.size());
    for (auto& array : soa.centre) array.reserve(scene.size());
    for (usize i = 0; i < scene.size(); ++i) {
        const Sphere& s = scene.spheres[i];
        const Aabb& b = scene.boxes[i];
        const Vec3 c = scene.centres[i], e = scene.extents[i];
        const f32 sphere_values[]{s.centre_m.x, s.centre_m.y, s.centre_m.z, s.radius_m};
        const f32 box_values[]{b.min_m.x, b.min_m.y, b.min_m.z, b.max_m.x, b.max_m.y, b.max_m.z};
        const f32 centre_values[]{c.x, c.y, c.z, e.x, e.y, e.z};
        for (usize k = 0; k < 4; ++k) soa.sphere[k].push_back(sphere_values[k]);
        for (usize k = 0; k < 6; ++k) {
            soa.min_max[k].push_back(box_values[k]);
            soa.centre[k].push_back(centre_values[k]);
        }
    }
    return soa;
}

// What the scalar classify says, for each form.
struct Expected {
    std::vector<FrustumRelation> sphere, min_max, centre;
};

Expected expected_of(const Frustum& frustum, const Scene& scene) {
    Expected expected;
    for (usize i = 0; i < scene.size(); ++i) {
        expected.sphere.push_back(classify(frustum, scene.spheres[i]));
        expected.min_max.push_back(classify(frustum, scene.boxes[i]));
        const Vec3 c = scene.centres[i], e = scene.extents[i];
        expected.centre.push_back(classify(frustum, Aabb{c - e, c + e}));
        const Obb identity{c, e, quat_identity};
        CHECK(classify(frustum, identity) == classify(frustum, enclosing_aabb(identity)));
    }
    return expected;
}

u64 expected_word(const std::vector<FrustumRelation>& relations, usize word, usize count) {
    u64 bits = 0;
    for (usize i = word * 64; i < std::min(count, word * 64 + 64); ++i) {
        bits |= static_cast<u64>(relations[i] != FrustumRelation::outside) << (i - word * 64);
    }
    return bits;
}

struct Counts {
    std::array<usize, 3> by_relation{};
};

Counts count_relations(const std::vector<FrustumRelation>& relations) {
    Counts counts;
    for (const auto r : relations) ++counts.by_relation[static_cast<usize>(r)];
    return counts;
}

// Runs one kernel pair on the first count objects and compares every output with the scalar.
void check_form(const BatchKernels& kernels, const f32* planes, const char* form,
                CogitarCullRelations* relations, CogitarCullMask* mask,
                const std::vector<const f32*>& arrays, const std::vector<FrustumRelation>& expected,
                usize count) {
    CAPTURE(std::string(form));
    CAPTURE(count);
    CAPTURE(static_cast<int>(kernels.tier));
    std::vector<u8> out(count + guard, guard_byte);
    CHECK(relations(planes, arrays.data(), out.data(), count) == 0);
    usize bad = 0, first_bad = 0;
    for (usize i = 0; i < count; ++i) {
        if (out[i] != static_cast<u8>(expected[i]) && bad++ == 0) first_bad = i;
    }
    CAPTURE(first_bad);
    CHECK(bad == 0);
    for (usize i = count; i < count + guard; ++i) CHECK(out[i] == guard_byte);

    const usize words = (count + 63) / 64;
    std::vector<u64> bits(words + 1, guard_word);
    CHECK(mask(planes, arrays.data(), bits.data(), count) == 0);
    usize bad_words = 0;
    for (usize w = 0; w < words; ++w) bad_words += bits[w] != expected_word(expected, w, count);
    CHECK(bad_words == 0);
    CHECK(bits[words] == guard_word);
}

void check_scene(const Frustum& frustum, const Scene& scene, const Soa& soa,
                 const Expected& expected, const std::vector<usize>& sizes) {
    const auto tiers = tiers_under_test();
    REQUIRE(!tiers.empty());
    const std::array<f32, 24> planes = pack_planes(frustum);
    const auto pointers = [](const auto& arrays) {
        std::vector<const f32*> out;
        for (const auto& array : arrays) out.push_back(array.data());
        return out;
    };
    const auto sphere = pointers(soa.sphere);
    const auto min_max = pointers(soa.min_max);
    const auto centre = pointers(soa.centre);
    for (const auto* kernels : tiers) {
        for (const usize count : sizes) {
            REQUIRE(count <= scene.size());
            check_form(*kernels, planes.data(), "sphere", kernels->cull_sphere_relations,
                       kernels->cull_sphere_mask, sphere, expected.sphere, count);
            check_form(*kernels, planes.data(), "min_max", kernels->cull_min_max_relations,
                       kernels->cull_min_max_mask, min_max, expected.min_max, count);
            check_form(*kernels, planes.data(), "centre", kernels->cull_centre_relations,
                       kernels->cull_centre_mask, centre, expected.centre, count);
        }
    }
}

std::vector<usize> lengths_up_to(usize limit) {
    std::vector<usize> sizes;
    for (usize n = 1; n <= 17; ++n) sizes.push_back(n);
    for (const usize n : {31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000,
                          4095, 4096, 4097, 10'007, 100'003, 1'000'000}) {
        if (n < limit) sizes.push_back(n);
    }
    sizes.push_back(limit);
    return sizes;
}

}

TEST_CASE("culling_tiers_match_scalar_classify_on_random_scenes_from_one_to_a_million") {
    for (const Camera& camera : cameras()) {
        CAPTURE(camera.name);
        const usize count = scaled(camera.max_count);
        const Scene scene = random_scene(count, 0xc011 + static_cast<u32>(camera.name.size()));
        const Soa soa = soa_of(scene);
        const Expected expected = expected_of(camera.frustum, scene);
        // A scene where one relation never occurs would test nothing.
        for (const auto* relations : {&expected.sphere, &expected.min_max, &expected.centre}) {
            const Counts counts = count_relations(*relations);
            for (const usize n : counts.by_relation) CHECK(n > 0);
        }
        check_scene(camera.frustum, scene, soa, expected, lengths_up_to(count));
    }
}

TEST_CASE("culling_tiers_match_scalar_classify_at_face_contacts") {
    for (const Camera& camera : cameras()) {
        CAPTURE(camera.name);
        const Scene scene = boundary_scene(camera.frustum, 3000, 0xface + static_cast<u32>(camera.name.size()));
        REQUIRE(scene.size() >= 1000);
        const Soa soa = soa_of(scene);
        const Expected expected = expected_of(camera.frustum, scene);
        // Contact must produce both verdicts around it, or the scene is not near a boundary.
        CHECK(count_relations(expected.sphere).by_relation[0] > 0);
        CHECK(count_relations(expected.sphere).by_relation[1] > 0);
        CHECK(count_relations(expected.min_max).by_relation[0] > 0);
        CHECK(count_relations(expected.min_max).by_relation[1] > 0);
        std::vector<usize> sizes = lengths_up_to(scene.size());
        check_scene(camera.frustum, scene, soa, expected, sizes);
    }
}

TEST_CASE("culling_tiers_match_scalar_classify_on_extremes_and_degenerate_bounds") {
    const Scene scene = extreme_scene();
    const Soa soa = soa_of(scene);
    for (const Camera& camera : cameras()) {
        CAPTURE(camera.name);
        const Expected expected = expected_of(camera.frustum, scene);
        std::vector<usize> sizes;
        for (usize n = 1; n <= scene.size(); ++n) sizes.push_back(n);
        check_scene(camera.frustum, scene, soa, expected, sizes);
    }
}

TEST_CASE("culling_touching_bounds_count_as_intersecting_in_every_tier") {
    // x_clip = x / 32 and y_clip = y / 16, so the side faces are x = +-32 and y = +-16, and
    // every plane value is exact in f32.
    const Frustum frustum = frustum_of(orthographic_reversed_z(64, 32, 1, 11), ClipConvention::vulkan);
    Scene scene;
    // Repeated, so the touching cases sit in different lanes and tails.
    for (int repeat = 0; repeat < 3; ++repeat) {
        scene.add_sphere({0, 0, -5}, 1);
        scene.add_sphere({33, 0, -5}, 1);
        scene.add_sphere({33.5f, 0, -5}, 1);
        scene.add_sphere({-31, 15, -5}, 1);
        scene.add_sphere({-34, -18, -5}, 1);
        scene.add_sphere({0, 0, -5}, 0);
        scene.add_sphere({32, 0, -5}, 0);
        scene.add_sphere({32.0001f, 0, -5}, 0);
        scene.add_corners({0, 0, -6}, {1, 1, -5});
        scene.add_corners({32, 0, -6}, {33, 1, -5});
        scene.add_corners({32.5f, 0, -6}, {33, 1, -5});
        scene.add_corners({-33, -17, -6}, {-32, -16, -5});
        scene.add_corners({-33, -17, -6}, {-32.5f, -16.5f, -5});
        scene.add_corners({5, 5, -5}, {5, 5, -5});
        scene.add_corners({32, 16, -5}, {32, 16, -5});
        scene.add_corners({32, 16.0001f, -5}, {32, 16.0001f, -5});
    }
    const Soa soa = soa_of(scene);
    const Expected expected = expected_of(frustum, scene);
    const auto inside = FrustumRelation::inside;
    const auto touching = FrustumRelation::intersecting;
    const auto outside = FrustumRelation::outside;
    const std::vector<FrustumRelation> verdicts{inside, touching, outside, touching,
                                                outside, inside, touching, outside};
    for (usize i = 0; i < scene.size(); ++i) {
        CAPTURE(i);
        CHECK(expected.sphere[i] == verdicts[i % 8]);
        CHECK(expected.min_max[i] == verdicts[i % 8]);
        CHECK(expected.centre[i] == verdicts[i % 8]);
    }
    check_scene(frustum, scene, soa, expected, {1, 2, 3, 5, 7, 8, 9, 15, 16, 17, scene.size()});
}

namespace {

template <class T>
auto heap_prefix(const std::vector<T>& source, usize count) {
    auto values = std::make_unique_for_overwrite<T[]>(count);
    std::copy_n(source.begin(), count, values.get());
    return values;
}

// Runs the public functions of one bound type against the scalar results.
template <class Bounds>
void check_api(const Frustum& frustum, const Bounds& bounds, const std::vector<FrustumRelation>& expected,
               usize count, const char* form) {
    CAPTURE(std::string(form));
    CAPTURE(count);
    std::vector<FrustumRelation> out(count + guard, static_cast<FrustumRelation>(guard_byte));
    classify(frustum, bounds, std::span<FrustumRelation>(out).first(count));
    usize bad = 0;
    for (usize i = 0; i < count; ++i) bad += out[i] != expected[i];
    CHECK(bad == 0);
    for (usize i = count; i < out.size(); ++i) CHECK(static_cast<u8>(out[i]) == guard_byte);

    const usize words = (count + 63) / 64;
    std::vector<u64> mask(words + 1, guard_word);
    visible_mask(frustum, bounds, std::span<u64>(mask).first(words));
    usize bad_words = 0;
    for (usize w = 0; w < words; ++w) bad_words += mask[w] != expected_word(expected, w, count);
    CHECK(bad_words == 0);
    CHECK(mask[words] == guard_word);

    std::vector<u32> indices(count + guard, 0xdeadbeefu);
    const usize written = visible_indices(frustum, bounds, std::span<u32>(indices).first(count));
    std::vector<u32> wanted;
    for (usize i = 0; i < count; ++i) {
        if (expected[i] != FrustumRelation::outside) wanted.push_back(static_cast<u32>(i));
    }
    REQUIRE(written == wanted.size());
    CHECK(std::equal(wanted.begin(), wanted.end(), indices.begin()));
    for (usize i = count; i < indices.size(); ++i) CHECK(indices[i] == 0xdeadbeefu);
}

}

TEST_CASE("culling_public_functions_match_scalar_classify_for_every_bound_form_and_length") {
    for (const Camera& camera : cameras()) {
        // Finite perspective and orthographic cover the conventions; the rest run the tiers above.
        if (camera.name.find("infinite") != std::string::npos ||
            camera.name.find("off-axis") != std::string::npos) {
            continue;
        }
        CAPTURE(camera.name);
        const usize total = 20'000;
        const Scene scene = random_scene(total, 0xa91 + static_cast<u32>(camera.name.size()));
        const Soa soa = soa_of(scene);
        const Expected expected = expected_of(camera.frustum, scene);
        for (const usize count : {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 63, 64, 65, 511, 512, 513, 4095,
                                  4096, 4097, 5000, 12'345, 20'000}) {
            // No spare input lanes: an overread of a short SIMD tail must reach an ASan redzone.
            const auto prefix_arrays = [&]<usize N>(const std::array<std::vector<f32>, N>& source) {
                std::array<std::unique_ptr<f32[]>, N> storage;
                for (usize i = 0; i < N; ++i) storage[i] = heap_prefix(source[i], count);
                return storage;
            };
            const auto s = prefix_arrays(soa.sphere);
            const auto m = prefix_arrays(soa.min_max);
            const auto c = prefix_arrays(soa.centre);
            const auto aos_spheres = heap_prefix(scene.spheres, count);
            const auto aos_boxes = heap_prefix(scene.boxes, count);
            const auto span = [&](const auto& array) {
                return std::span<const f32>(array.get(), count);
            };
            const SphereSoa spheres{span(s[0]), span(s[1]), span(s[2]), span(s[3])};
            const AabbMinMaxSoa min_max{span(m[0]), span(m[1]), span(m[2]),
                                       span(m[3]), span(m[4]), span(m[5])};
            const AabbCentreExtentSoa centre{span(c[0]), span(c[1]), span(c[2]),
                                            span(c[3]), span(c[4]), span(c[5])};
            check_api(camera.frustum, spheres, expected.sphere, count, "sphere soa");
            check_api(camera.frustum, min_max, expected.min_max, count, "min max soa");
            check_api(camera.frustum, centre, expected.centre, count, "centre extent soa");
            check_api(camera.frustum, std::span<const Sphere>(aos_spheres.get(), count),
                      expected.sphere, count, "sphere aos");
            check_api(camera.frustum, std::span<const Aabb>(aos_boxes.get(), count),
                      expected.min_max, count, "box aos");
        }
    }
}

TEST_CASE("culling_dispatch_uses_the_requested_tier_when_supported") {
    CHECK(math::detail::batch_kernels(math::batch_kernel_tier()) != nullptr);
    const char* forced = std::getenv("COGITAR_FORCE_TIER");
    if (forced == nullptr || forced[0] == '\0') return;
    for (const auto tier : hx::test::all_tiers) {
        if (std::string_view(forced) == hx::test::tier_label(tier) &&
            cpu::kernel_tier_supported_on_host(tier)) {
            CHECK(math::batch_kernel_tier() == tier);
            return;
        }
    }
}

TEST_CASE("culling_centre_form_flags_corners_the_scalar_classify_rejects_in_every_tier") {
    const Frustum frustum = frustum_of(orthographic_reversed_z(64, 32, 1, 11), ClipConvention::vulkan);
    const std::array<f32, 24> planes = pack_planes(frustum);
    struct Bad {
        f32 centre, extent;
    };
    const f32 nan = std::numeric_limits<f32>::quiet_NaN();
    const std::array<Bad, 5> bad_boxes{Bad{f32_max, f32_max}, Bad{-f32_max, f32_max},
                                       Bad{0.0f, -1.0f}, Bad{nan, 1.0f}, Bad{1.0f, nan}};
    for (const auto* kernels : tiers_under_test()) {
        CAPTURE(static_cast<int>(kernels->tier));
        for (const Bad bad : bad_boxes) {
            for (usize count = 1; count <= 17; ++count) {
                for (usize at = 0; at < count; ++at) {
                    CAPTURE(count);
                    CAPTURE(at);
                    std::array<std::vector<f32>, 6> in;
                    for (usize k = 0; k < 6; ++k) in[k].assign(count, k < 3 ? 0.0f : 1.0f);
                    for (usize k = 0; k < 3; ++k) {
                        in[k][at] = bad.centre;
                        in[k + 3][at] = bad.extent;
                    }
                    const f32* arrays[6]{in[0].data(), in[1].data(), in[2].data(),
                                         in[3].data(), in[4].data(), in[5].data()};
                    std::vector<u8> relations(count);
                    std::vector<u64> mask((count + 63) / 64);
                    CHECK(kernels->cull_centre_relations(planes.data(), arrays, relations.data(),
                                                         count) != 0);
                    CHECK(kernels->cull_centre_mask(planes.data(), arrays, mask.data(), count) != 0);
                    // The same values as corners are a valid box for the other form.
                    if (std::isfinite(bad.centre) && std::isfinite(bad.extent) && bad.extent >= 0) {
                        CHECK(kernels->cull_min_max_mask(planes.data(), arrays, mask.data(),
                                                         count) == 0);
                    }
                }
            }
        }
    }
}

#if defined(HX_POSIX)
namespace {

Frustum death_frustum() {
    return frustum_of(orthographic_reversed_z(64, 32, 1, 11), ClipConvention::vulkan);
}

void scalar_overflowing_corner() {
    const Vec3 centre{f32_max, 0, 0}, extent{f32_max, 0, 0};
    (void)classify(death_frustum(), Aabb{centre - extent, centre + extent});
}

// A span of length one for every array of a centre and extent box.
struct OneBox {
    f32 centre = f32_max, extent = f32_max, zero = 0.0f;
    AabbCentreExtentSoa soa() const {
        const std::span<const f32> c(&centre, 1), e(&extent, 1), z(&zero, 1);
        return {c, z, z, e, z, z};
    }
};

void batch_classify_overflowing_corner() {
    const OneBox box;
    FrustumRelation out{};
    classify(death_frustum(), box.soa(), std::span<FrustumRelation>(&out, 1));
}

void batch_mask_overflowing_corner() {
    const OneBox box;
    u64 mask = 0;
    visible_mask(death_frustum(), box.soa(), std::span<u64>(&mask, 1));
}

void batch_indices_overflowing_corner() {
    const OneBox box;
    u32 index = 0;
    (void)visible_indices(death_frustum(), box.soa(), std::span<u32>(&index, 1));
}

struct Three {
    std::array<f32, 3> x{0, 1, 2}, y{0, 1, 2}, z{0, 1, 2}, r{1, 1, 1};
    SphereSoa soa() const { return {x, y, z, r}; }
};

void classify_output_too_short() {
    const Three three;
    std::array<FrustumRelation, 2> out{};
    classify(death_frustum(), three.soa(), out);
}

void classify_output_too_long() {
    const Three three;
    std::array<FrustumRelation, 4> out{};
    classify(death_frustum(), three.soa(), out);
}

void mask_has_wrong_word_count() {
    const Three three;
    std::array<u64, 2> mask{};
    visible_mask(death_frustum(), three.soa(), mask);
}

void indices_capacity_too_small() {
    const Three three;
    std::array<u32, 2> indices{};
    (void)visible_indices(death_frustum(), three.soa(), indices);
}

void soa_arrays_differ_in_length() {
    const Three three;
    const SphereSoa soa{std::span<const f32>(three.x).first(2), three.y, three.z, three.r};
    std::array<FrustumRelation, 3> out{};
    classify(death_frustum(), soa, out);
}

void aos_output_too_short() {
    const std::array<Sphere, 3> spheres{};
    std::array<FrustumRelation, 2> out{};
    classify(death_frustum(), spheres, out);
}

}

TEST_CASE("culling_rejects_a_box_whose_corner_overflows_as_scalar_classify_does") {
    CHECK(test::child_rejects(scalar_overflowing_corner));
    CHECK(test::child_rejects(batch_classify_overflowing_corner));
    CHECK(test::child_rejects(batch_mask_overflowing_corner));
    CHECK(test::child_rejects(batch_indices_overflowing_corner));
}

TEST_CASE("culling_rejects_mismatched_lengths_and_too_little_output") {
    CHECK(test::child_rejects(classify_output_too_short));
    CHECK(test::child_rejects(classify_output_too_long));
    CHECK(test::child_rejects(mask_has_wrong_word_count));
    CHECK(test::child_rejects(indices_capacity_too_small));
    CHECK(test::child_rejects(soa_arrays_differ_in_length));
    CHECK(test::child_rejects(aos_output_too_short));
}
#endif
