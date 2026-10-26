#include <opencv2/opencv.hpp>
#include <torch/script.h>
#include <vector>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <random>

#include "superevent/superevent_settings.hpp"
#include "superevent/tensor_ring_buffer.hpp"
#include "superevent/superevent_util_inl.hpp"

TEST(SuperEvent, TensorRingBufferTest) {
    int max_chunk_len = 110000;
    int num_updates = 1000;
    int buffer_len = 100000;
    auto inputs = torch::arange(num_updates * max_chunk_len).reshape({num_updates, max_chunk_len});
    auto rand_len = torch::randint(max_chunk_len, num_updates);
    auto sample_idxs = -torch::arange(buffer_len) -1;

    // Create buffer
    auto buffer = superevent::TensorRingBuffer{buffer_len};

    // Full ground truth tensor
    auto ground_truth = torch::zeros(buffer_len);

    // Test
    bool failed = false;
    for (int i=0; i<num_updates; ++i) {
        auto input_tensor = inputs[i].slice(0, 0, rand_len[i].item<int>());
        if (rand_len[i].item<bool>()) {
            ground_truth = torch::cat({ground_truth, input_tensor}, 0);
        }

        // Update buffer
        buffer.update(input_tensor);

        // Get values by indeces
        auto gt_idxs_ret = ground_truth.index({sample_idxs});
        auto buffer_idxs_ret = buffer.index(sample_idxs).to(torch::kCPU);
        EXPECT_TRUE(torch::all(gt_idxs_ret == buffer_idxs_ret).item<bool>()) 
        << "Mismatch at update " << i 
        << "\nGround truth sample: " << gt_idxs_ret.slice(0, 0, 10) 
        << "\nBuffer sample: " << buffer_idxs_ret.slice(0, 0, 10);
    }
}

TEST(SuperEvent, UndistortionMappingTest) {
    // 1. Setup HD image dimensions and camera parameters
    cv::Size shape(1280, 720);

    // Camera matrix configured for 1280x720
    cv::Mat K_cv = (cv::Mat_<double>(3,3) << 
        1050.0,    0.0,  600.0,
           0.0, 1050.0,  432.1,
           0.0,    0.0,    1.0);

    cv::Mat D_cv = (cv::Mat_<double>(1,5) << -0.28, 0.06, 0.001, -0.0005, 0.0);

    // 2. Generate 5000 random distorted keypoints across the frame
    const int num_points = 5000;
    std::vector<cv::Point2f> cv_distorted_pts;
    
    std::mt19937 rng(42); 
    std::uniform_real_distribution<float> dist_x(0.0f, static_cast<float>(shape.width - 1));
    std::uniform_real_distribution<float> dist_y(0.0f, static_cast<float>(shape.height - 1));

    for (int i = 0; i < num_points; ++i) {
        cv_distorted_pts.push_back(cv::Point2f(dist_x(rng), dist_y(rng)));
    }

    // 3. Ground Truth: Compute undistorted points via native OpenCV
    std::vector<cv::Point2f> cv_undistorted_pts;
    cv::undistortPoints(cv_distorted_pts, cv_undistorted_pts, K_cv, D_cv, cv::Mat(), K_cv);

    // 4. Test Target: Compute map via our new undistortPoints-based generator
    // This outputs an absolute [H, W, 2] tensor on the GPU
    torch::Tensor absolute_map_gpu = superevent::precomputeUndistortionMap(
        shape, K_cv, D_cv, superevent::kDevice);

    // Format input keypoints into a GPU tensor of shape [1, N, 2]
    cv::Mat pt_matrix(num_points, 2, CV_32F, cv_distorted_pts.data());
    torch::Tensor kp_tensor = torch::from_blob(pt_matrix.data, {num_points, 2}, torch::kFloat32)
                                   .clone()
                                   .to(superevent::kDevice);

    torch::Tensor gpu_undistorted_pts = superevent::undistortPoints(shape, absolute_map_gpu, kp_tensor);

    // Pull results to CPU
    torch::Tensor cpu_results = gpu_undistorted_pts.to(torch::kCPU);
    auto results_accessor = cpu_results.accessor<float, 2>();

    // 6. Assert and Validate
    // Because both methods rely on the exact same internal OpenCV math, the error 
    // is virtually zero. The only variance comes from bilinear sub-pixel interpolation.
    const float max_allowed_pixel_error = 0.005f; 

    for (int i = 0; i < num_points; ++i) {
        float expected_x = cv_undistorted_pts[i].x;
        float expected_y = cv_undistorted_pts[i].y;

        float actual_x = results_accessor[i][0];
        float actual_y = results_accessor[i][1];

        // NO MORE CLAMPING ERRORS! Out-of-bounds coordinates like 1413.56 pass cleanly.
        EXPECT_NEAR(actual_x, expected_x, max_allowed_pixel_error) 
            << "Mismatch at keypoint index " << i << " (X coordinate)";
        EXPECT_NEAR(actual_y, expected_y, max_allowed_pixel_error) 
            << "Mismatch at keypoint index " << i << " (Y coordinate)";
    }
}
// The event loaders are an optional target, so their tests only exist when they were built (and, for the RAW reader,
// when the Metavision backend is available); SUPEREVENT_TEST_HAVE_EVENT_LOADERS is set by CMake accordingly.
#if defined(SUPEREVENT_TEST_HAVE_EVENT_LOADERS) && defined(SUPEREVENT_HAVE_OPENEB)

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>

#include "superevent/event_loaders.hpp"

namespace {

constexpr int64_t kTOffsetUs{1643091436100949};  // a plausible recording time, in epoch microseconds
constexpr int64_t kOtherTOffsetUs{999999999999999};

/// @brief Fixture writing header-only RAW files: readRawTOffsetMicrosec() parses nothing but the header,
/// so the files need no event data at all to exercise it.
class RawHeaderTest: public ::testing::Test {
protected:
    void SetUp() override {
        dir_ = std::filesystem::temp_directory_path() / "superevent_raw_header_test";
        std::filesystem::remove_all(dir_);
        std::filesystem::create_directories(dir_);
    }

    void TearDown() override {
        std::filesystem::remove_all(dir_);
    }

    /// @brief Writes a RAW file holding just a header and returns its path.
    /// @param t_offset_us_field Value of the "% t_offset_us <value>" line, or nullopt to leave the field out.
    std::string writeRawFile(const std::string& name, const std::optional<std::string>& t_offset_us_field) const {
        const std::string path = (dir_ / (name + ".raw")).string();
        std::ofstream ofs(path, std::ios::binary);
        ofs << "% date 2022-01-25 06:17:16\n"
            << "% format EVT2;width=640;height=480\n"
            << "% integrator_name Prophesee\n";
        if (t_offset_us_field) {
            ofs << "% t_offset_us " << t_offset_us_field.value() << "\n";
        }
        ofs << "% end\n";
        return path;
    }

    std::filesystem::path dir_;
};

}  // namespace

TEST_F(RawHeaderTest, ReadsTOffsetOfSingleFile) {
    EXPECT_EQ(superevent::readRawTOffsetMicrosec(writeRawFile("with", std::to_string(kTOffsetUs))), kTOffsetUs);

    // A recording written without the field is timestamped relative to its own start only.
    EXPECT_EQ(superevent::readRawTOffsetMicrosec(writeRawFile("without", std::nullopt)), std::nullopt);

    // The value keeps whatever padding it was written with.
    EXPECT_EQ(superevent::readRawTOffsetMicrosec(writeRawFile("padded", " " + std::to_string(kTOffsetUs) + " \r")),
              kTOffsetUs);
}

TEST_F(RawHeaderTest, RejectsMalformedTOffset) {
    EXPECT_THROW(superevent::readRawTOffsetMicrosec(writeRawFile("text", "abc")), std::runtime_error);
    EXPECT_THROW(superevent::readRawTOffsetMicrosec(writeRawFile("trailing", "123abc")), std::runtime_error);
    EXPECT_THROW(superevent::readRawTOffsetMicrosec(writeRawFile("negative", "-123")), std::runtime_error);
    EXPECT_THROW(superevent::readRawTOffsetMicrosec((dir_ / "does_not_exist.raw").string()), std::runtime_error);
}

TEST_F(RawHeaderTest, CombinesTOffsetOfOneRecordingsFiles) {
    const std::string with = writeRawFile("with", std::to_string(kTOffsetUs));
    const std::string also_with = writeRawFile("also_with", std::to_string(kTOffsetUs));
    const std::string without = writeRawFile("without", std::nullopt);
    const std::string other = writeRawFile("other", std::to_string(kOtherTOffsetUs));

    // No file states when it was recorded, so the recording only knows its own clock.
    EXPECT_EQ(superevent::readRawTOffsetMicrosec(std::vector<std::string>{}), std::nullopt);
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({without}), std::nullopt);
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({without, without}), std::nullopt);

    // One file stating it is enough, whichever of them it is: they share a clock.
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({with}), kTOffsetUs);
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({with, without}), kTOffsetUs);
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({without, with}), kTOffsetUs);

    // Several of them may state it, as long as they agree.
    EXPECT_EQ(superevent::readRawTOffsetMicrosec({with, also_with}), kTOffsetUs);
    EXPECT_THROW(superevent::readRawTOffsetMicrosec({with, other}), std::runtime_error);
    EXPECT_THROW(superevent::readRawTOffsetMicrosec({with, without, other}), std::runtime_error);
}

#endif  // SUPEREVENT_TEST_HAVE_EVENT_LOADERS && SUPEREVENT_HAVE_OPENEB
