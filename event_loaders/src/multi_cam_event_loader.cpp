#include "superevent/event_loaders/multi_cam_event_loader.hpp"

#include <algorithm>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <utility>

#include <glog/logging.h>

#include "superevent/event_loaders/csv_event_loader.hpp"
#include "superevent/event_loaders/hdf5_event_loader.hpp"
#include "superevent/event_loaders/synced_raw_event_loader.hpp"

namespace superevent {

namespace {
/// @brief Infers a camera's event file encoding from the extension actually present on disk.
EventFileType inferEventFileType(const std::string& dataPath) {
    if (std::filesystem::exists(dataPath + ".raw")) {
        return EventFileType::Raw;
    }
    if (std::filesystem::exists(dataPath + ".hdf5") || std::filesystem::exists(dataPath + ".h5")) {
        return EventFileType::Hdf5;
    }
    if (std::filesystem::exists(dataPath + ".csv") || std::filesystem::exists(dataPath + ".txt")) {
        return EventFileType::Csv;
    }
    throw std::runtime_error("Could not find event data file at " + dataPath + "<.raw|.hdf5|.h5|.csv|.txt>");
}
}  // namespace

MultiCamEventLoader::MultiCamEventLoader(const std::vector<std::string>& dataPaths, double slicingFrequency,
        const std::optional<EventDownsampleParameters> downsampleParams) {
    if (dataPaths.empty()) {
        throw std::runtime_error("MultiCamEventLoader needs at least one camera.");
    }
    if (slicingFrequency <= 0.0) {
        throw std::runtime_error("MultiCamEventLoader needs a positive slicing frequency, got " +
            std::to_string(slicingFrequency) + " Hz.");
    }
    loaders_.resize(dataPaths.size());

    std::vector<EventFileType> fileTypes;
    fileTypes.reserve(dataPaths.size());
    for (const std::string& dataPath : dataPaths) {
        fileTypes.emplace_back(inferEventFileType(dataPath));
    }

    // Raw recordings are only supported as a synchronized pair, which one loader reads as a unit, so
    // set those up first; everything else is set up camera by camera below.
    std::vector<size_t> rawIndices;
    for (size_t i = 0; i < fileTypes.size(); ++i) {
        if (fileTypes[i] == EventFileType::Raw) {
            rawIndices.emplace_back(i);
        }
    }
    if (!rawIndices.empty()) {
#ifdef SUPEREVENT_HAVE_OPENEB
        if (rawIndices.size() != 2) {
            throw std::runtime_error("Raw (.raw) event recordings are only supported as a synchronized stereo pair, "
                "i.e. exactly two of them; found " + std::to_string(rawIndices.size()) + ".");
        }
        const std::string& masterPath = dataPaths[rawIndices.front()];
        const std::string& slavePath = dataPaths[rawIndices.back()];
        LOG(INFO) << "Setting up synchronized raw event loader for " << masterPath << ".raw and " << slavePath << ".raw";
        // The raw loader takes the downsample parameters but masks no events itself, and warns about it.
        auto masterLoader = std::make_unique<SyncedRawEventLoader>(masterPath, slavePath, slicingFrequency,
                                                                  downsampleParams);
        SyncedRawEventLoader* masterPtr = masterLoader.get();
        loaders_[rawIndices.front()] = std::move(masterLoader);
        // The slave adapter hands out what the master cached, so the master has to be queried first; the
        // in-order iteration in getEventsUntilTimeMicrosec() guarantees that, as the master comes first here.
        loaders_[rawIndices.back()] = std::make_unique<SyncedRawSlaveEventLoader>(masterPtr, downsampleParams);
#else
        throw std::runtime_error("Found a .raw event recording, but OpenEB support is disabled. "
            "Re-configure with -DHAVE_OPENEB=ON to read Prophesee .raw recordings.");
#endif
    }

    for (size_t i = 0; i < dataPaths.size(); ++i) {
        if (fileTypes[i] == EventFileType::Raw) {
            continue;  // set up as a pair above
        }
        LOG(INFO) << "Setting up event loader for " << dataPaths[i];
        if (fileTypes[i] == EventFileType::Hdf5) {
#ifdef SUPEREVENT_HAVE_H5CPP
            loaders_[i] = std::make_unique<Hdf5EventLoader>(dataPaths[i], downsampleParams);
#else
            throw std::runtime_error("Found an HDF5 event file at " + dataPaths[i] + ", but h5cpp support is "
                "disabled. Re-configure with -DHAVE_H5CPP=ON.");
#endif
        } else {
            loaders_[i] = std::make_unique<CsvEventLoader>(dataPaths[i], downsampleParams);
        }
    }

    // The rig's streams only start once all cameras have data, and end as soon as the first one runs
    // out. Not every encoding knows its end upfront, in which case only the nullptr returned by
    // getEventsUntilTimeMicrosec() signals it.
    start_time_microsec_ = std::numeric_limits<int64_t>::min();
    t_offsets_microsec_.reserve(loaders_.size());
    for (size_t i = 0; i < loaders_.size(); ++i) {
        t_offsets_microsec_.emplace_back(loaders_[i]->getTimeOffsetMicrosec());
        start_time_microsec_ = std::max(start_time_microsec_, loaders_[i]->getStartTimeMicrosec());
        if (fileTypes[i] == EventFileType::Raw) {
            continue;  // end time unknown upfront
        }
        const int64_t endTimeMicrosec = loaders_[i]->getEndTimeMicrosec();
        end_time_microsec_ = end_time_microsec_ ? std::min(end_time_microsec_.value(), endTimeMicrosec)
                                               : endTimeMicrosec;
    }
}

std::optional<std::vector<EventChunkPtr>> MultiCamEventLoader::getEventsUntilTimeMicrosec(int64_t t_microsec) {
    std::vector<EventChunkPtr> eventChunks;
    eventChunks.reserve(loaders_.size());
    for (std::unique_ptr<EventLoaderInterface>& loader : loaders_) {
        EventChunkPtr eventChunk = loader->getEventsUntilTimeMicrosec(t_microsec);
        if (!eventChunk) {
            return std::nullopt;  // this camera's stream ended, so the rig's did
        }
        eventChunks.emplace_back(std::move(eventChunk));
    }
    return eventChunks;
}

}  // namespace superevent
