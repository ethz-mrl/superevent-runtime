#include "superevent/event_loaders/hdf5_event_loader.hpp"

#ifdef SUPEREVENT_HAVE_H5CPP

#include <cstdlib>

#include <glog/logging.h>

namespace superevent {

Hdf5EventLoader::Hdf5EventLoader(const std::string& path,
        const std::optional<EventDownsampleParameters> downsample_params)
    : EventLoaderInterface(downsample_params) {
    if(!std::getenv("HDF5_PLUGIN_PATH")) {
       LOG(WARNING) << "HDF5_PLUGIN_PATH not set. If a HDF5 filter is required (e.g., blosc or zstd), please download its plugins and \"export HDF5_PLUGIN_PATH=path/to/plugin/dir\".";
    }

    // Read h5 file
    auto infile = hdf5::file::open(findEventFile(path, {".h5", ".hdf5"}), hdf5::file::AccessFlags::ReadOnly);
    auto rootGroup = infile.root();

    // Extract datasets
    ms_to_idx_dataset_ = rootGroup.get_dataset("ms_to_idx");
    t_dataset_ = rootGroup.get_dataset("events/t");
    x_dataset_ = rootGroup.get_dataset("events/x");
    y_dataset_ = rootGroup.get_dataset("events/y");
    p_dataset_ = rootGroup.get_dataset("events/p");
    if (rootGroup.exists("t_offset")) {
        hdf5::node::Dataset t_offset_dataset = rootGroup.get_dataset("t_offset");
        if (t_offset_dataset.dataspace().size() == 1) {  // scalar
            t_offset_dataset.read(t_offset_microsec_);
        } else {  // array
            hdf5::dataspace::Hyperslab selection{{0}, {1}};
            t_offset_dataset.read(t_offset_microsec_, selection);
        }
    }

    // Set amount of events and start time
    hdf5::dataspace::Simple t_dataspace(t_dataset_.dataspace());
    hdf5::dataspace::Hyperslab selection{{0}, {1}};
    t_dataset_.read(start_time_microsec_, selection);
    start_time_microsec_ += t_offset_microsec_;
    hdf5::dataspace::Simple ms_to_idx_dataspace(ms_to_idx_dataset_.dataspace());
    last_t_millisec_ = ms_to_idx_dataspace.current_dimensions()[0] - 1;
}

EventChunkPtr Hdf5EventLoader::getEventsUntilTimeMicrosec(int64_t t_microsec) {
    if (finished_) {
        return nullptr;
    }
    auto event_chunk = std::make_shared<EventsSoA>();
    uint64_t next_event_idx;
    int64_t t_millisec = (t_microsec - t_offset_microsec_) / 1'000L; // convert t to ms
    if (t_millisec <= 0) {
        return event_chunk;
    }
    if (t_millisec > last_t_millisec_) {
        t_millisec = last_t_millisec_;
        finished_ = true;
    }
    hdf5::dataspace::Hyperslab ms_selection{{static_cast<uint64_t>(t_millisec)}, {1}};
    ms_to_idx_dataset_.read(next_event_idx, ms_selection);

    event_chunk->resize(next_event_idx - current_event_idx_);
    hdf5::dataspace::Hyperslab selection{{current_event_idx_}, {next_event_idx - current_event_idx_}};
    t_dataset_.read(event_chunk->ts, selection);
    x_dataset_.read(event_chunk->xs, selection);
    y_dataset_.read(event_chunk->ys, selection);
    p_dataset_.read(event_chunk->ps, selection);

    // Filter if downsampling is required
    if (downsample_parameters_) {
        auto downsampled_event_chunk = std::make_shared<EventsSoA>(event_chunk->size());
        for (const auto& e : *event_chunk) {
            if (keepEventAfterDownsampling(e)) {
                downsampled_event_chunk->emplace_back(e);
            }
        }
        event_chunk = std::move(downsampled_event_chunk);
    }

    current_event_idx_ = next_event_idx;
    return event_chunk;
}

}  // namespace superevent

#endif  // SUPEREVENT_HAVE_H5CPP
