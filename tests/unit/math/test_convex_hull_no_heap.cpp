#include "cogitar/math/convex_hull.hpp"
#include "convex_hull_clouds.hpp"

#include <cstddef>
#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

using namespace hx;
using namespace hx::math;
using namespace hx::test;

namespace {
usize allocations = 0;

void* allocate(usize size, usize alignment = alignof(std::max_align_t)) {
    ++allocations;
    usize space = size + alignment;
    void* raw = std::malloc(space + sizeof(void*));
    if (!raw) std::abort();
    void* result = static_cast<void**>(raw) + 1;
    if (!std::align(alignment, size, result, space)) std::abort();
    static_cast<void**>(result)[-1] = raw;
    return result;
}

void release(void* p) noexcept {
    if (p) std::free(static_cast<void**>(p)[-1]);
}
}

void* operator new(usize n) {
    return allocate(n);
}

void* operator new[](usize n) {
    return allocate(n);
}

void* operator new(usize n, std::align_val_t a) {
    return allocate(n, static_cast<usize>(a));
}

void* operator new[](usize n, std::align_val_t a) {
    return allocate(n, static_cast<usize>(a));
}

void operator delete(void* p) noexcept {
    release(p);
}

void operator delete[](void* p) noexcept {
    release(p);
}

void operator delete(void* p, usize) noexcept {
    release(p);
}

void operator delete[](void* p, usize) noexcept {
    release(p);
}

void operator delete(void* p, std::align_val_t) noexcept {
    release(p);
}

void operator delete[](void* p, std::align_val_t) noexcept {
    release(p);
}

void operator delete(void* p, usize, std::align_val_t) noexcept {
    release(p);
}

void operator delete[](void* p, usize, std::align_val_t) noexcept {
    release(p);
}

int main() {
    visit_hull_inputs([](const Points& points, const ConvexHullOptions& options) {
        // A counter that misses library allocations would also report zero here.
        const usize before = allocations;
        const auto owned = build_convex_hull(points, options);
        if (points.size() >= 4 && allocations == before) std::abort();
        HullBuffers buffers(convex_hull_sizes(points.size(), options));
        const usize ready = allocations;
        const auto result =
            build_convex_hull_into(points, buffers.output(), buffers.scratch, options);
        if (allocations != ready || result.has_value() != owned.has_value()) std::abort();
        if (owned) {
            const auto short_output = build_convex_hull_into(points, {}, buffers.scratch, options);
            const auto short_work = build_convex_hull_into(points, buffers.output(), {}, options);
            if (allocations != ready || short_output || short_work) std::abort();
        }
    });
}
