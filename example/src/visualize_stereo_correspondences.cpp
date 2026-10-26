#include <iostream>
#include <vector>
#include <string>
#include <array>
#include <fstream>
#include <limits>
#include <optional>
#include <utility>
#include <yaml-cpp/yaml.h>
#include <opencv2/opencv.hpp>

#include "superevent/event_typedefs.hpp"
#include "superevent/superevent.hpp"
#include "superevent/event_loaders.hpp"

/// @brief Everything example/config.yaml provides. Stereo correspondences are computed in the
/// distorted image planes, so no intrinsics/extrinsics are needed -- only the (shared) sensor
/// resolution and the inference settings.
struct ExampleConfig {
    cv::Size2i shape{0, 0};
    double event_slicing_frequency{20.};  // inference frequency [Hz]
    double detection_threshold{0.01};
    int max_num_keypoints{-1};  // -1 for all keypoints
    // Unset deactivates Lowe ratio filtering of the stereo matches.
    std::optional<float> lowe_ratio{std::nullopt};
};

ExampleConfig parseConfig(const std::string& filepath) {
    ExampleConfig parsed;
    const YAML::Node config = YAML::LoadFile(filepath);

    // 1. Image dimensions, shared by both cameras of the stereo pair
    if (!config["image_dimension"] || !config["image_dimension"].IsSequence()) {
        throw std::runtime_error("'image_dimension' is missing or not a sequence in " + filepath);
    }
    const auto dims = config["image_dimension"].as<std::vector<int>>();
    if (dims.size() != 2) {
        throw std::runtime_error("'image_dimension' in " + filepath + " must have 2 elements "
            "([width, height]), got " + std::to_string(dims.size()) + ".");
    }
    parsed.shape.width = dims[0];
    parsed.shape.height = dims[1];

    // 2. Event slicing (i.e. inference) frequency
    if (config["event_slicing_frequency"]) {
        parsed.event_slicing_frequency = config["event_slicing_frequency"].as<double>();
        if (parsed.event_slicing_frequency <= 0.) {
            throw std::runtime_error("'event_slicing_frequency' in " + filepath + " must be positive.");
        }
    } else {
        LOG(WARNING) << "No 'event_slicing_frequency' given in " << filepath << ", using "
                     << parsed.event_slicing_frequency << " Hz.";
    }

    // 3. SuperEvent inference settings
    const YAML::Node superevent_node = config["superevent"];
    if (!superevent_node) {
        LOG(WARNING) << "No 'superevent' node in " << filepath << ", using default settings.";
        return parsed;
    }
    if (superevent_node["detection_threshold"]) {
        parsed.detection_threshold = superevent_node["detection_threshold"].as<double>();
    }
    if (superevent_node["max_num_keypoints"]) {
        parsed.max_num_keypoints = superevent_node["max_num_keypoints"].as<int>();
    }
    if (superevent_node["lowe_ratio"]) {
        parsed.lowe_ratio = superevent_node["lowe_ratio"].as<float>();
    }

    return parsed;
}

int main(int argc, char **argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_stderrthreshold = 0;  // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
    FLAGS_colorlogtostderr = 1;

    if (argc < 3) {
        throw std::runtime_error(std::string("Usage: ") + argv[0]
            + " <config_file.yaml> <sequence_directory>");
    }
    std::string config_path = argv[1];
    const ExampleConfig config = parseConfig(config_path);

    // Initialize SuperEvent
    superevent::SuperEvent superevent(config.shape, 2, config.detection_threshold, config.max_num_keypoints);
    auto& ts_generator = superevent.getTsGeneratorRef();

    const double kEventSlicingFrequency{config.event_slicing_frequency};
    const int64_t kPeriodMicrosec{static_cast<int64_t>(1e6 / kEventSlicingFrequency)};

    // Initialize the event loader: it infers each camera's file encoding and takes care of encodings
    // that span both cameras (a synchronized .raw pair), handing out one chunk per camera per slice.
    const std::string data_path = argv[2];
    superevent::MultiCamEventLoader event_loader({data_path + "/cam0/data", data_path + "/cam1/data"},
        kEventSlicingFrequency, ts_generator.getDownsampleParameters());
    // The chunks keep each recording's own timestamps; the generator adds these offsets.
    ts_generator.setEpochOffsetsMicrosec(event_loader.getTimeOffsetsMicrosec());
    const int64_t start_time = event_loader.getStartTimeMicrosec();
    // Not every encoding knows its end upfront (.raw does not); rely on the loader's EOF signalling then.
    const int64_t end_time = event_loader.getEndTimeMicrosec().value_or(std::numeric_limits<int64_t>::max());

    // Processing loop
    int64_t t_current_us{start_time + kPeriodMicrosec};
    while(t_current_us < end_time) {

        // Load the events of both cameras until the current time (nullopt => end of stream)
        const std::optional<std::vector<superevent::EventChunkPtr>> event_chunk_ptr_vec =
            event_loader.getEventsUntilTimeMicrosec(t_current_us);
        if (!event_chunk_ptr_vec) {
            break;
        }

        // Wait until the previous update was processed
        while (ts_generator.isTsPrepFrozen()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Feed events to TsGenerator
        ts_generator.batchUpdate(event_chunk_ptr_vec.value());
        ts_generator.freezeTsPreparation(true);

        // Get matches to display
        std::vector<std::vector<cv::KeyPoint>> correspondences(2);
        superevent.correspondencesFromStereoEventStream(correspondences, false, config.lowe_ratio);

        // Visualize time surfaces
        std::vector<cv::Mat> ts_vis_vec(2);
        superevent.getVisFrames(ts_vis_vec);
        cv::Mat ts_vis;
        hconcat(ts_vis_vec[0], ts_vis_vec[1], ts_vis);

        // Draw matches
        for (size_t i = 0; i < correspondences[0].size(); ++i) {
            correspondences[1][i].pt.x += config.shape.width;
            cv::line(ts_vis, correspondences[0][i].pt,  correspondences[1][i].pt, cv::Scalar(0, 255, 0), 1, cv::LINE_AA);
        }

        // Display
        cv::namedWindow("Time Surfaces", cv::WINDOW_AUTOSIZE);
        cv::imshow("Time Surfaces", ts_vis);
        cv::waitKey(1);

        // Update time
        t_current_us += kPeriodMicrosec;
    }

    cv::destroyAllWindows();

    // Print the GPU section timing report (empty unless built with -DSUPEREVENT_TIMING=BUILTIN/OKVIS).
    const std::string timing_report = superevent::report();
    if (!timing_report.empty()) {
        LOG(INFO) << "\n" << timing_report;
    }

    return 0;
}