#pragma once

#include <stdint.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "superevent/event_typedefs.hpp"

namespace superevent{

enum class EventFileType{Csv, Hdf5, Raw};

/// @brief Returns the path of the event file, i.e. @p path_without_extension with the first of
/// @p extensions (e.g. ".csv") for which a file exists.
/// @throw std::runtime_error if there is no such file.
std::string findEventFile(const std::string& path_without_extension, const std::vector<std::string>& extensions);

/// @brief Common interface of the readers turning a recorded event stream into event chunks.
/// @note Time bases: getStartTimeMicrosec(), getEndTimeMicrosec() and the t_microsec argument of
/// getEventsUntilTimeMicrosec() are all expressed in the recording's external time base (typically
/// epoch microseconds), so that they line up with the other modalities of a dataset. The timestamps
/// of the events inside the returned chunks, on the other hand, may be file-local (e.g. starting at
/// zero for a Prophesee .raw recording). getTimeOffsetMicrosec() converts between the two, letting
/// consumers re-apply the offset once (see TSGenerator) rather than shifting every single event.
class EventLoaderInterface {
public:
    EventLoaderInterface (const std::optional<EventDownsampleParameters> downsample_params=std::nullopt)
        : downsample_parameters_{downsample_params}
    {}
    virtual ~EventLoaderInterface() = default;
    virtual inline int getNextEvent(Event&) {throw std::runtime_error("EventLoaderInterface::getNextEvent() not implemented!");}
    /// @brief Returns the events up to (and including) t_microsec, or nullptr once no more events are available.
    virtual EventChunkPtr getEventsUntilTimeMicrosec(int64_t) {throw std::runtime_error("EventLoaderInterface::getEventsUntilTimeMicrosec() not implemented!");}
    virtual int64_t getStartTimeMicrosec() const = 0;
    virtual int64_t getEndTimeMicrosec() const {throw std::runtime_error("EventLoaderInterface::getEndTimeMicrosec() not implemented!");};
    /// @brief Offset [us] from the timestamps of the events in the returned chunks to the external
    /// time base of getStartTimeMicrosec() / getEndTimeMicrosec(): event timestamp + offset =
    /// external timestamp. Encodings whose event timestamps are absolute already return 0.
    virtual int64_t getTimeOffsetMicrosec() const {return 0;}

protected:
    bool keepEventAfterDownsampling(const Event&);

    const std::optional<EventDownsampleParameters> downsample_parameters_{std::nullopt};
};

}  // namespace superevent
