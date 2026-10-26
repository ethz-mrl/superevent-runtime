#pragma once

#include <stdint.h>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "superevent/event_loaders/event_loader_interface.hpp"

namespace superevent{

/// @brief Reads the recorded event streams of all cameras of a rig as one unit: it infers each
/// camera's file encoding, builds the matching loader -- handling encodings that are inherently
/// multi-camera, such as a synchronized Prophesee .raw pair, internally -- and hands out one event
/// chunk per camera per slice, in the camera order the constructor was given. That order is the
/// batch order TSGenerator::batchUpdate() expects.
/// @note The cameras need not share a time base: each one reports its own offset (see
/// getTimeOffsetsMicrosec()), so a .raw recording relative to its own start can sit next to a .csv
/// one with absolute timestamps. Whoever consumes the chunks has to apply the offsets per camera,
/// which is what TSGenerator::setEpochOffsetsMicrosec() is for.
class MultiCamEventLoader {
public:
    /// @param dataPaths Per-camera path of the event file without its extension, in batch order.
    /// @param slicingFrequency Rate [Hz] at which getEventsUntilTimeMicrosec() will be called; only
    ///        needed by encodings that slice internally (.raw).
    /// @param downsampleParams ROI/divisor downsampling, if any.
    MultiCamEventLoader(const std::vector<std::string>& dataPaths, double slicingFrequency,
                        const std::optional<EventDownsampleParameters> downsampleParams = std::nullopt);

    /// @brief Number of cameras, i.e. the size of the vector getEventsUntilTimeMicrosec() returns.
    inline size_t numCameras() const {return loaders_.size();}

    /// @brief Time [us] from which on every camera has events, i.e. when the rig's streams start.
    inline int64_t getStartTimeMicrosec() const {return start_time_microsec_;}

    /// @brief Time [us] up to which every camera has events, or nullopt if no camera knows its end
    /// upfront (a .raw recording does not, see SyncedRawEventLoader).
    inline std::optional<int64_t> getEndTimeMicrosec() const {return end_time_microsec_;}

    /// @brief Each camera's offset [us] to the external time base, in batch order, see
    /// EventLoaderInterface::getTimeOffsetMicrosec(). Hand these to the consumer of the chunks (see
    /// TSGenerator::setEpochOffsetsMicrosec()), whose timestamps are the ones the offsets apply to.
    inline const std::vector<int64_t>& getTimeOffsetsMicrosec() const {return t_offsets_microsec_;}

    /// @brief Returns every camera's events up to (and including) t_microsec, in batch order, or
    /// nullopt once any camera ran out of data, i.e. the rig's streams ended.
    /// @note An individual chunk may be empty; that is a quiet period, not the end of the stream.
    std::optional<std::vector<EventChunkPtr>> getEventsUntilTimeMicrosec(int64_t t_microsec);

private:
    std::vector<std::unique_ptr<EventLoaderInterface>> loaders_; ///< by camera, in batch order
    int64_t start_time_microsec_{0};
    std::optional<int64_t> end_time_microsec_{std::nullopt};
    std::vector<int64_t> t_offsets_microsec_; ///< by camera, in batch order
};

}  // namespace superevent
