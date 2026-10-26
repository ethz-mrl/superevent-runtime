#pragma once

#include <stdint.h>
#include <fstream>
#include <optional>
#include <string>

#include "superevent/event_loaders/event_loader_interface.hpp"

namespace superevent{

class CsvEventLoader: public EventLoaderInterface {
public:
    CsvEventLoader(const std::string&, const std::optional<EventDownsampleParameters> = std::nullopt);
    int getNextEvent(Event&);
    inline int64_t getStartTimeMicrosec() const override {
        return start_time_microsec_;
    }
    EventChunkPtr getEventsUntilTimeMicrosec(int64_t) override;
    inline int64_t getEndTimeMicrosec() const override {return end_time_microsec_;}

private:
    const std::string file_path_;
    std::ifstream infile_;
    int64_t start_time_microsec_{0};
    int64_t end_time_microsec_{0};
};

}  // namespace superevent
