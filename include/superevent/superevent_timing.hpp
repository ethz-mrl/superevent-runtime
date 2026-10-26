// Lightweight, self-contained timing backend for SuperEvent.
//
// Only compiled/included when SUPEREVENT_TIMING=BUILTIN (see superevent_gpu_timing.hpp).
// Provides a minimal RAII timer and a process-wide statistics registry, mirroring the small
// subset of the okvis timing API that SuperEvent uses, so the repo can measure GPU sections
// without depending on okvis. Header-only (C++17 inline statics); no Boost.
#pragma once

#include <chrono>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>

namespace superevent {
namespace timing {

/// @brief Process-wide registry accumulating per-tag timing statistics. Thread-safe: SuperEvent
/// records timings from the (locked, multi-threaded) time-surface preparation path.
class Timing {
public:
    static Timing& instance() {
        static Timing timing;
        return timing;
    }

    void addTime(const std::string& tag, double seconds) {
        std::lock_guard<std::mutex> lock(mutex_);
        Stat& s = stats_[tag];
        ++s.count;
        s.total_seconds += seconds;
        s.min_seconds = std::min(s.min_seconds, seconds);
        s.max_seconds = std::max(s.max_seconds, seconds);
    }

    /// @brief Render a sorted per-tag table (count, total, mean, min, max).
    static std::string print() {
        Timing& self = instance();
        std::lock_guard<std::mutex> lock(self.mutex_);
        std::ostringstream out;
        out << "SuperEvent Timing\n";
        if (self.stats_.empty()) {
            out << "  (no samples)\n";
            return out.str();
        }
        for (const auto& [tag, s] : self.stats_) {  // std::map => sorted by tag
            const double mean_ms = 1e3 * s.total_seconds / static_cast<double>(s.count);
            out << "  " << std::left << std::setw(48) << tag << std::right << std::fixed
                << std::setprecision(3)
                << "  n=" << std::setw(7) << s.count
                << "  total " << std::setw(9) << 1e3 * s.total_seconds << " ms"
                << "  mean " << std::setw(8) << mean_ms << " ms"
                << "  [" << std::setw(8) << 1e3 * s.min_seconds << ", "
                << std::setw(8) << 1e3 * s.max_seconds << "] ms\n";
        }
        return out.str();
    }

    static void clear() {
        Timing& self = instance();
        std::lock_guard<std::mutex> lock(self.mutex_);
        self.stats_.clear();
    }

private:
    struct Stat {
        std::size_t count{0};
        double total_seconds{0.0};
        double min_seconds{std::numeric_limits<double>::max()};
        double max_seconds{0.0};
    };
    std::mutex mutex_;
    std::map<std::string, Stat> stats_;
};

/// @brief RAII timer mirroring the subset of okvis::timing::Timer that SuperEvent uses.
/// Auto-starts on construction unless @p constructStopped is true; records elapsed wall-clock
/// time into the Timing registry on stop() (or on destruction if still running).
class Timer {
public:
    explicit Timer(std::string tag, bool constructStopped = false)
        : tag_(std::move(tag)) {
        if (!constructStopped) {
            start();
        }
    }

    ~Timer() {
        if (timing_) {
            stop();
        }
    }

    // Non-copyable; movable with disarm so a moved-from timer records nothing.
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    Timer(Timer&& other) noexcept
        : tag_(std::move(other.tag_)), start_time_(other.start_time_), timing_(other.timing_) {
        other.timing_ = false;
    }
    Timer& operator=(Timer&&) = delete;

    void start() {
        start_time_ = std::chrono::steady_clock::now();
        timing_ = true;
    }

    void stop() {
        if (!timing_) {
            return;
        }
        const std::chrono::duration<double> elapsed =
            std::chrono::steady_clock::now() - start_time_;
        Timing::instance().addTime(tag_, elapsed.count());
        timing_ = false;
    }

    bool isTiming() const { return timing_; }

private:
    std::string tag_;
    std::chrono::steady_clock::time_point start_time_;
    bool timing_{false};
};

}  // namespace timing
}  // namespace superevent
