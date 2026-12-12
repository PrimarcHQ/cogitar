#include "cogitar/math/convex_hull.hpp"
#include "convex_hull_clouds.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <ratio>
#include <utility>

namespace {

using namespace hx;
using namespace hx::math;
using namespace hx::test;

constexpr usize round_count = 7;

// The allocation header keeps the size so delete can update the live count.
constexpr usize header_size_bytes = alignof(std::max_align_t);
usize live_size_bytes = 0;
usize peak_size_bytes = 0;

void* counted_allocate(usize size_bytes) {
    void* block = std::malloc(size_bytes + header_size_bytes);
    if (block == nullptr) std::abort();
    *static_cast<usize*>(block) = size_bytes;
    live_size_bytes += size_bytes;
    peak_size_bytes = std::max(peak_size_bytes, live_size_bytes);
    return static_cast<char*>(block) + header_size_bytes;
}

void counted_free(void* pointer) noexcept {
    if (pointer == nullptr) return;
    void* block = static_cast<char*>(pointer) - header_size_bytes;
    live_size_bytes -= *static_cast<usize*>(block);
    std::free(block);
}

struct Row {
    f64 median_ms;
    f64 min_ms;
    usize peak_bytes;
    usize vertex_count;
    usize face_count;
};

Row measure(const Points& points) {
    using Clock = std::chrono::steady_clock;
    std::array<f64, round_count> samples_ms{};
    Row row{};
    for (f64& sample_ms : samples_ms) {
        const usize live_before = live_size_bytes;
        peak_size_bytes = live_before;
        const auto start = Clock::now();
        const auto hull = build_convex_hull(points);
        sample_ms = std::chrono::duration<f64, std::milli>(Clock::now() - start).count();
        if (!hull) std::abort();
        row.peak_bytes = peak_size_bytes - live_before;
        row.vertex_count = hull->vertices_m.size();
        row.face_count = hull->faces.size();
    }
    std::ranges::sort(samples_ms);
    row.median_ms = samples_ms[round_count / 2];
    row.min_ms = samples_ms.front();
    return row;
}

}

void* operator new(usize size_bytes) {
    return counted_allocate(size_bytes);
}

void* operator new[](usize size_bytes) {
    return counted_allocate(size_bytes);
}

void operator delete(void* pointer) noexcept {
    counted_free(pointer);
}

void operator delete[](void* pointer) noexcept {
    counted_free(pointer);
}

void operator delete(void* pointer, usize) noexcept {
    counted_free(pointer);
}

void operator delete[](void* pointer, usize) noexcept {
    counted_free(pointer);
}

int main() {
    std::printf("cloud,points,median_ms,min_ms,peak_kib,vertices,faces\n");
    for (const u32 count : {1000u, 10000u, 100000u}) {
        const std::array<std::pair<const char*, Points>, 4> clouds{{
            {"sphere", sphere_surface(count, 1.0f, 0x100u + count)},
            {"cube", cube_surface(count, 0.75f, 0x200u + count)},
            {"cylinder", cylinder_surface(count, 0.5f, 2.0f, 0x300u + count)},
            {"clusters", clusters(count, 0x400u + count)},
        }};
        for (const auto& [name, points] : clouds) {
            const Row row = measure(points);
            std::printf("%s,%u,%.3f,%.3f,%.1f,%zu,%zu\n", name, count, row.median_ms, row.min_ms,
                        static_cast<f64>(row.peak_bytes) / 1024.0, row.vertex_count,
                        row.face_count);
        }
    }
}
