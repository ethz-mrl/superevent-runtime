#include "superevent/event_loaders/synced_raw_event_loader.hpp"

#ifdef SUPEREVENT_HAVE_OPENEB

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include <glog/logging.h>
#include <metavision/sdk/base/utils/generic_header.h>
#include <metavision/sdk/stream/synced_camera_system_builder.h>

namespace superevent {

namespace {
Metavision::SyncedCameraStreamsSlicer makeSyncedRawSlicer(
        const std::string& masterPath, const std::string& slavePath, double fps) {
    Metavision::SyncedCameraSystemBuilder builder;
    builder.set_file_config_hints(Metavision::FileConfigHints{}.real_time_playback(false));
    builder.add_record_path(masterPath + ".raw");
    builder.add_record_path(slavePath + ".raw");
    auto [master, slaves] = builder.build();

    const Metavision::timestamp slicePeriodMicrosec{
        static_cast<Metavision::timestamp>(std::round(1e6 / fps))};
    return Metavision::SyncedCameraStreamsSlicer(
        std::move(master), std::move(slaves),
        Metavision::SyncedCameraStreamsSlicer::SliceCondition::make_n_us(slicePeriodMicrosec),
        SyncedRawEventLoader::kMaxQueueSize_);
}

}  // namespace

std::optional<int64_t> readRawTOffsetMicrosec(const std::string& rawPath) {
    std::ifstream ifs(rawPath, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Could not open RAW file: " + rawPath);
    }
    // Neither the header parsing nor the lookup throws: a file without a header yields no fields,
    // and an absent field yields an empty value.
    const Metavision::GenericHeader header(ifs);
    const std::string rawValue = header.get_field("t_offset_us");

    // Trim, since a header value carries whatever padding it was written with (e.g. a trailing \r).
    constexpr const char* kWhitespace = " \t\r\n";
    const size_t first = rawValue.find_first_not_of(kWhitespace);
    if (first == std::string::npos) {
        return std::nullopt;
    }
    const std::string value = rawValue.substr(first, rawValue.find_last_not_of(kWhitespace) - first + 1);

    int64_t tOffsetUs{0};
    size_t numParsed{0};
    try {
        tOffsetUs = std::stoll(value, &numParsed);
    } catch (const std::exception&) {
        numParsed = 0;  // report as malformed below, rather than propagating stoll's own exception
    }
    if (numParsed != value.size() || tOffsetUs < 0) {
        throw std::runtime_error("Malformed t_offset_us in " + rawPath + ": <" + value + ">");
    }
    return tOffsetUs;
}

std::optional<int64_t> readRawTOffsetMicrosec(const std::vector<std::string>& rawPaths) {
    std::optional<int64_t> tOffsetUs;
    std::string declaringPath;
    for (const std::string& rawPath : rawPaths) {
        const std::optional<int64_t> pathTOffsetUs = readRawTOffsetMicrosec(rawPath);
        if (!pathTOffsetUs) {
            continue;  // this file does not say when it was recorded, so it cannot disagree either
        }
        if (tOffsetUs && pathTOffsetUs.value() != tOffsetUs.value()) {
            throw std::runtime_error("t_offset_us disagrees between the files of one recording: " + declaringPath +
                " says " + std::to_string(tOffsetUs.value()) + " us, " + rawPath + " says " +
                std::to_string(pathTOffsetUs.value()) + " us; the files of one recording share a clock, so they must "
                "agree on when it started.");
        }
        tOffsetUs = pathTOffsetUs;
        declaringPath = rawPath;
    }
    return tOffsetUs;
}

SyncedRawEventLoader::SyncedRawEventLoader(
        const std::string& masterPath, const std::string& slavePath, double fps,
        const std::optional<EventDownsampleParameters> downsampleParams)
    : EventLoaderInterface(downsampleParams)
    , slicer_(makeSyncedRawSlicer(masterPath, slavePath, fps)) {
    sliceIt_ = slicer_.begin();
    sliceEnd_ = slicer_.end();

    if (sliceIt_ == sliceEnd_) {
        throw std::runtime_error(
            "No events found in raw files " + masterPath + ".raw / " + slavePath + ".raw");
    }

    if (downsample_parameters_ && SuperEventSettings::kDownsamplingByDecimation) {
        LOG(WARNING) << unmaskedDownsamplingWarning(downsample_parameters_.value());
    }

    // A recording is timestamped relative to its own start; the header's t_offset_us (written by the recorder, if at
    // all) puts it back onto the absolute clock the other modalities use. Both files of the pair are timestamped in the
    // master's clock, so it is enough for one of them to carry the offset -- but not for them to disagree on it.
    t_offset_microsec_ = readRawTOffsetMicrosec({masterPath + ".raw", slavePath + ".raw"}).value_or(0L);

    if (sliceIt_->master_events && !sliceIt_->master_events->empty()) {
        start_time_microsec_ = sliceIt_->master_events->front().t + t_offset_microsec_;
    } else {
        start_time_microsec_ = sliceIt_->t + t_offset_microsec_;
    }
}

EventChunkPtr SyncedRawEventLoader::getEventsUntilTimeMicrosec(int64_t /*t_microsec*/) {
    if (sliceIt_ == sliceEnd_) {
        // Only this signals true end-of-stream. An empty slice below is a normal, valid chunk
        // (e.g. a quiet period for one camera) and must not be confused with EOF.
        lastSlaveEvents_ = nullptr;
        return nullptr;
    }
    EventChunkPtr masterEvents = sliceIt_->master_events;
    if (!masterEvents) {
        masterEvents = std::make_shared<EventsSoA>();
    }
    if (!sliceIt_->slave_events.empty() && sliceIt_->slave_events.front()) {
        lastSlaveEvents_ = sliceIt_->slave_events.front();
    } else {
        lastSlaveEvents_ = std::make_shared<EventsSoA>();
    }
    ++sliceIt_;
    return masterEvents;
}

}  // namespace superevent

#endif  // SUPEREVENT_HAVE_OPENEB
