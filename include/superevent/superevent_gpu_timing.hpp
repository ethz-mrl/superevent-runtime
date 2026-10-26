#pragma once

#include <optional>
#include <string>

// GPU section timing helpers.
//
// The backend is selected at build time by the SUPEREVENT_TIMING CMake option, which defines:
//   (nothing)                 -> timing disabled: zero-overhead no-ops
//   SUPEREVENT_TIMING_BUILTIN -> lightweight built-in stats timer (superevent_timing.hpp)
//   SUPEREVENT_TIMING_OKVIS   -> delegate to okvis::TimerSwitchable so SuperEvent's sections show
//                                up in okvis's unified okvis::timing::Timing report
//
// When timing is enabled and compiling for GPU, stop() first calls cudaDeviceSynchronize() so the
// measured interval reflects completed GPU work (this can reduce performance, hence it is opt-in).

#if defined(SUPEREVENT_TIMING_OKVIS) || defined(SUPEREVENT_TIMING_BUILTIN)
#define SUPEREVENT_TIMING_ENABLED
#endif

#if defined(SUPEREVENT_TIMING_ENABLED) && defined(SUPEREVENT_USE_GPU)
#include <cuda_runtime_api.h>
#endif

#if defined(SUPEREVENT_TIMING_OKVIS)
#include <okvis/timing/Timer.hpp>
#elif defined(SUPEREVENT_TIMING_BUILTIN)
#include "superevent/superevent_timing.hpp"
#endif

namespace superevent {

#ifdef SUPEREVENT_TIMING_ENABLED

namespace timing {
#if defined(SUPEREVENT_TIMING_OKVIS)
using Timer = okvis::TimerSwitchable;
// In BUILTIN mode superevent::timing::Timer is already provided by superevent_timing.hpp.
#endif
}  // namespace timing

using GpuTimingHandle = std::optional<timing::Timer>;

/// @brief Start timing a GPU section identified by @p tag. Returned handle auto-starts the timer.
__inline__ GpuTimingHandle startMeasureGPUTiming(const std::string& tag) {
    // Returned as a prvalue: C++17 guaranteed copy-elision constructs it directly in the caller,
    // so the timer is never moved/copied and its destructor cannot double-stop.
    return GpuTimingHandle(std::in_place, tag);
}

/// @brief Stop a timer started with startMeasureGPUTiming(). On GPU builds, synchronizes first so
/// the measured interval includes the queued GPU work.
__inline__ void stopMeasureGPUTiming(GpuTimingHandle& t) {
#ifdef SUPEREVENT_USE_GPU
    cudaDeviceSynchronize();
#endif
    if (t) {
        t->stop();
    }
}

/// @brief Human-readable report of accumulated timings.
__inline__ std::string report() {
#if defined(SUPEREVENT_TIMING_OKVIS)
    return okvis::timing::Timing::print();
#else
    return timing::Timing::print();
#endif
}

#else  // timing disabled: zero-overhead no-ops

struct GpuTimingHandle {};

__inline__ GpuTimingHandle startMeasureGPUTiming(const std::string&) { return {}; }
__inline__ void stopMeasureGPUTiming(const GpuTimingHandle&) {}
__inline__ std::string report() { return {}; }

#endif  // SUPEREVENT_TIMING_ENABLED

}  // namespace superevent
