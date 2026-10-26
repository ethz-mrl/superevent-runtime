#include <iostream>
#include <sstream>
#include <stdexcept>

#include "superevent/event_loaders/csv_event_loader.hpp"

namespace superevent {

CsvEventLoader::CsvEventLoader(const std::string& path,
        const std::optional<EventDownsampleParameters> downsample_params)
    : EventLoaderInterface(downsample_params)
    , file_path_(findEventFile(path, {".csv", ".txt"}))
    , infile_(file_path_) {
    Event e{};
    if (getNextEvent(e)) {
        throw std::runtime_error("No events found in file " + file_path_);
    }
    start_time_microsec_ = e.t;

    // Get last event (source: https://stackoverflow.com/questions/11876290/c-fastest-way-to-read-only-last-line-of-text-file)
    infile_.seekg(-4, std::ios_base::end);  // Event line must have at least 4 elements
    bool keepLooping = true;
    char ch;
    while(keepLooping) {
        infile_.get(ch);                            // Get current byte's data
        std::streampos pos = infile_.tellg();
        if(pos <= 1 || pos == std::streampos(-1)) {             // If the data was at or before the 0th byte
            throw std::runtime_error(file_path_ + " is empty.");
        }
        else if(ch == '\n') {                   // If the data was a newline
            keepLooping = false;                // Stop at the current position.
        }
        else {                                  // If the data was neither a newline nor at the 0 byte
            infile_.seekg(-2, std::ios_base::cur);        // Move to the front of that data, then to the front of the data before it
        }
    }

    getNextEvent(e);
    end_time_microsec_ = e.t;

    // Reset to start of file
    infile_.seekg(0);
}

int CsvEventLoader::getNextEvent(Event& e) {
    std::string line;
    if (!std::getline(infile_, line)) {return 1;};
    std::istringstream iss(line);

    // Read line
    if (!(iss >> e.t >> e.x >> e.y >> e.p)) { throw std::runtime_error("Could not read events."); } // error
    return 0;
}

EventChunkPtr CsvEventLoader::getEventsUntilTimeMicrosec(int64_t t) {
    Event e{};
    auto event_chunk = std::make_shared<EventsSoA>();
    while (true) {
        if (getNextEvent(e)) {
            return nullptr;
        }
        if (e.t > t) {return event_chunk;}  // We lose this single event, but we have enough
        if (keepEventAfterDownsampling(e)) {
            event_chunk->emplace_back(e);
        }
    }
}

}  // namespace superevent
