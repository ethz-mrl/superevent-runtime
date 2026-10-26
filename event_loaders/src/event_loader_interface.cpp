#include "superevent/event_loaders/event_loader_interface.hpp"

#include <filesystem>

namespace superevent {

std::string findEventFile(const std::string& path_without_extension, const std::vector<std::string>& extensions) {
    std::string tried;
    for (const std::string& extension : extensions) {
        const std::string path = path_without_extension + extension;
        if (std::filesystem::exists(path)) {
            return path;
        }
        tried += (tried.empty() ? "" : "|") + extension;
    }
    throw std::runtime_error("Could not find event data file at " + path_without_extension + "<" + tried + ">");
}

bool EventLoaderInterface::keepEventAfterDownsampling(const Event& e) {
    if (!downsample_parameters_) {
        // No downsampling set
        return true;
    }

    // Check ROI
    if (e.y <  downsample_parameters_.value().roi[0] ||
        e.y >= downsample_parameters_.value().roi[2]) {
            return false;
    }
    if (e.x <  downsample_parameters_.value().roi[1] ||
        e.x >= downsample_parameters_.value().roi[3]) {
            return false;
    }

    // Check divisor
    if  (downsample_parameters_.value().divisor > 1) {
        if ((e.x - downsample_parameters_.value().roi[1] - downsample_parameters_.value().shift())
                % downsample_parameters_.value().divisor != 0 ||
            (e.y - downsample_parameters_.value().roi[0] - downsample_parameters_.value().shift())
                % downsample_parameters_.value().divisor != 0) {
                    return false;
        }
        // Integers division rounds towards 0  but we want floor rounding
        if (e.x - downsample_parameters_.value().roi[1] - downsample_parameters_.value().shift() < 0 ||
            e.y - downsample_parameters_.value().roi[0] - downsample_parameters_.value().shift() < 0) {
                return false;
        }
    }

    // Passed all checks
    return true;
}

}  // namespace superevent
