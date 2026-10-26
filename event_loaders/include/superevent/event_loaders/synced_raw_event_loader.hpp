#pragma once

// Guarded so that this header can be included unconditionally: it expands to nothing when the
// build was configured without OpenEB/Metavision (-DHAVE_OPENEB=OFF).
#ifdef SUPEREVENT_HAVE_OPENEB

#include <stdint.h>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <metavision/sdk/stream/synced_camera_streams_slicer.h>

#include "superevent/event_loaders/event_loader_interface.hpp"

namespace superevent{

/// @brief Reads the "% t_offset_us <value>" field from the header of a Prophesee RAW file: the offset [us] from the
/// timestamps the recording carries (which are relative to its own start) to the absolute clock it was recorded on.
/// @return The offset [us], or std::nullopt if the file was written without a recording timestamp.
/// @note Also useful for putting other modalities recorded alongside onto the recording's own clock.
std::optional<int64_t> readRawTOffsetMicrosec(const std::string& rawPath);

/// @brief Combines the t_offset_us fields of the RAW files making up one recording into the single offset they share:
/// the files are timestamped in one clock, so at most one absolute start time can be right for all of them. Files
/// written without the field simply do not contribute one.
/// @return The offset [us] the files that carry one agree on, or std::nullopt if none of them carries one.
/// @throw std::runtime_error if two files carry a different offset.
std::optional<int64_t> readRawTOffsetMicrosec(const std::vector<std::string>& rawPaths);

/// @brief Loads synchronized events from a stereo pair of Prophesee .raw recordings (e.g. EVT2/EVT3),
/// using the OpenEB/Metavision SDK's SyncedCameraStreamsSlicer. This instance owns and advances the
/// shared slicer (acting as the "master" camera of the pair) and hands out its master-camera slice
/// directly (no copy). The paired camera's events are exposed via slaveEvents() for
/// SyncedRawSlaveEventLoader to pick up, without advancing the slicer a second time.
/// @note Downsample parameters are accepted, but requires the events filtered in pre-processing as 
/// no per-event masking is applied.
/// @note The recording's overall end time is not known upfront (unlike Csv/Hdf5): Metavision's
/// seek-index feature (offline_streaming_control()), which would provide it, is unreliable and can
/// throw std::bad_alloc on large recordings, so we avoid it entirely.
class SyncedRawEventLoader: public EventLoaderInterface {
public:
    static constexpr size_t kMaxQueueSize_{1}; ///< No prefetch depth needed beyond the current slice.

    SyncedRawEventLoader(const std::string& masterPath, const std::string& slavePath, double fps,
                         const std::optional<EventDownsampleParameters> downsampleParams = std::nullopt);
    inline int64_t getStartTimeMicrosec() const override {return start_time_microsec_;}
    EventChunkPtr getEventsUntilTimeMicrosec(int64_t) override;
    /// @note The events of the returned chunks keep the recording's own timestamps, which are
    /// relative to its start; the offset comes from the RAW header's t_offset_us field (0 if absent).
    inline int64_t getTimeOffsetMicrosec() const override {return t_offset_microsec_;}

    /// @brief Slave-camera events produced by the most recent getEventsUntilTimeMicrosec() call.
    inline EventChunkPtr slaveEvents() const {return lastSlaveEvents_;}

private:
    Metavision::SyncedCameraStreamsSlicer slicer_;
    Metavision::SyncedCameraStreamsSlicer::SliceIterator sliceIt_;
    Metavision::SyncedCameraStreamsSlicer::SliceIterator sliceEnd_;
    EventChunkPtr lastSlaveEvents_;
    int64_t start_time_microsec_{0};
    int64_t t_offset_microsec_{0};
};

/// @brief Thin adapter exposing the slave-camera stream of a SyncedRawEventLoader pair as its own
/// EventLoaderInterface, without driving the shared slicer itself (see SyncedRawEventLoader).
/// @note Takes the downsample parameters only to report them like any other loader; the master already
/// warned about them for the pair, so this one stays quiet.
class SyncedRawSlaveEventLoader: public EventLoaderInterface {
public:
    explicit SyncedRawSlaveEventLoader(SyncedRawEventLoader* master,
                                       const std::optional<EventDownsampleParameters> downsampleParams = std::nullopt)
        : EventLoaderInterface(downsampleParams), master_(master) {}
    inline int64_t getStartTimeMicrosec() const override {return master_->getStartTimeMicrosec();}
    inline EventChunkPtr getEventsUntilTimeMicrosec(int64_t) override {return master_->slaveEvents();}
    inline int64_t getTimeOffsetMicrosec() const override {return master_->getTimeOffsetMicrosec();}

private:
    SyncedRawEventLoader* master_; ///< Non-owning; owned alongside this instance by the caller.
};

}  // namespace superevent

#endif  // SUPEREVENT_HAVE_OPENEB
