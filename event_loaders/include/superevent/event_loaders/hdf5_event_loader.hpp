#pragma once

// Guarded so that this header can be included unconditionally: it expands to nothing when the
// build was configured without h5cpp (-DHAVE_H5CPP=OFF).
#ifdef SUPEREVENT_HAVE_H5CPP

#include <stdint.h>
#include <optional>
#include <string>

#include <h5cpp/hdf5.hpp>

#include "superevent/event_loaders/event_loader_interface.hpp"

namespace superevent{

class Hdf5EventLoader: public EventLoaderInterface {
public:
    Hdf5EventLoader(const std::string&, const std::optional<EventDownsampleParameters> = std::nullopt);
    inline int64_t getStartTimeMicrosec() const override {return start_time_microsec_;}
    inline int64_t getEndTimeMicrosec() const override {return 1000L * last_t_millisec_ + t_offset_microsec_;}
    EventChunkPtr getEventsUntilTimeMicrosec(int64_t) override;
    /// @note The events of the returned chunks keep the file's own (zero-based) timestamps.
    inline int64_t getTimeOffsetMicrosec() const override {return t_offset_microsec_;}

private:
    hdf5::node::Dataset ms_to_idx_dataset_;
    hdf5::node::Dataset t_dataset_;
    hdf5::node::Dataset x_dataset_;
    hdf5::node::Dataset y_dataset_;
    hdf5::node::Dataset p_dataset_;
    int64_t start_time_microsec_{0};
    int64_t last_t_millisec_{0};
    uint64_t current_event_idx_{0};
    int64_t t_offset_microsec_{0};
    bool finished_ = false;
};

}  // namespace superevent

#endif  // SUPEREVENT_HAVE_H5CPP
