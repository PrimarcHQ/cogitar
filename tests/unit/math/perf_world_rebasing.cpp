#include "cogitar/base/types.hpp"
#include "cogitar/math/vec.hpp"
#include "cogitar/math/world_position.hpp"
#include "perf_macos_qos.hpp"

#include <array>
#include <chrono>
#include <cstdio>

namespace {

using namespace hx;
using namespace hx::math;

constexpr usize position_count = 1024;

[[nodiscard]] WorldPosition from_cell_index(i64 index) noexcept {
    const f64 axis_m = static_cast<f64>(index) * rebase_cell_m;
    return WorldPosition{.x_m = axis_m, .y_m = 0.0, .z_m = 0.0};
}

}

int main() {
    perf_request_macos_interactive_qos();

    using Clock = std::chrono::steady_clock;
    std::array<WorldPosition, position_count> world{};
    std::array<Vec3, position_count> relatives{};
    RebaseOrigin origin{.origin_m = from_cell_index(0)};
    for (usize index = 0; index < position_count; ++index) {
        const f64 offset = static_cast<f64>(index) * 0.03125;
        world[index] =
            WorldPosition{.x_m = origin.origin_m.x_m + offset,
                          .y_m = origin.origin_m.y_m - offset,
                          .z_m = origin.origin_m.z_m + offset * 0.5};
        relatives[index] = to_relative(world[index], origin.origin_m);
    }

    constexpr usize iterations = 200000;
    const Clock::time_point relative_start = Clock::now();
    Vec3 checksum{};
    for (usize loop = 0; loop < iterations; ++loop) {
        const WorldPosition& position = world[loop % position_count];
        checksum = checksum + to_relative(position, origin.origin_m);
    }
    const f64 relative_ns =
        std::chrono::duration<f64, std::nano>(Clock::now() - relative_start).count() /
        static_cast<f64>(iterations);

    i64 camera_cell = 1;
    const Clock::time_point batch_start = Clock::now();
    usize rebase_count = 0;
    for (usize loop = 0; loop < iterations / position_count; ++loop) {
        camera_cell = 1 - camera_cell;
        const WorldPosition camera = from_cell_index(camera_cell);
        if (should_rebase_origin(camera, origin)) {
            const RebaseResult shift = rebase_origin(origin, camera);
            shift_relative_positions(shift.shift_relative_m, relatives);
            checksum = checksum + shift.shift_relative_m;
            origin.origin_m = shift.origin_m;
            ++rebase_count;
        }
    }
    const f64 batch_ns =
        std::chrono::duration<f64, std::nano>(Clock::now() - batch_start).count() /
        static_cast<f64>(iterations / position_count);

    std::printf("to_relative: %.2f ns\n", relative_ns);
    std::printf("rebase_shift_1k: %.2f ns per valid transition\n", batch_ns);
    std::printf("rebases %zu checksum %g %g %g\n", rebase_count, static_cast<f64>(checksum.x),
                static_cast<f64>(checksum.y), static_cast<f64>(checksum.z));
    return 0;
}
