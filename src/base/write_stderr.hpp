#pragma once

#include "cogitar/base/config.hpp"
#include "cogitar/base/types.hpp"

#if defined(HX_PLATFORM_WINDOWS)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace hx::base_detail {

// The fatal paths bypass stdio buffering and locks.
inline void write_stderr(const char* data, usize size_bytes) noexcept {
    while (size_bytes != 0) {
#if defined(HX_PLATFORM_WINDOWS)
        constexpr unsigned chunk_max = 1024;
        const auto chunk_bytes = static_cast<unsigned>(size_bytes < chunk_max ? size_bytes : chunk_max);
        const auto written_bytes = ::_write(2, data, chunk_bytes);
#else
        const auto written_bytes = ::write(STDERR_FILENO, data, size_bytes);
#endif
        if (written_bytes <= 0) {
            return;
        }
        const auto count = static_cast<usize>(written_bytes);
        data += count;
        size_bytes -= count;
    }
}

}
