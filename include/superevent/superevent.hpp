#pragma once

#include <glog/logging.h>
#include <opencv2/features2d.hpp>
#include <torch/torch.h>

#include "superevent/superevent_settings.hpp"
#include "superevent/ts_generator.hpp"

#ifdef SUPEREVENT_USE_SUPERLITE
#include <NvInfer.h>
#include <c10/cuda/CUDAStream.h>
#else
#include <torch/script.h>
#endif

namespace superevent{

class SuperEvent
{
public:
    SuperEvent(const cv::Size2i, const int, const double = 0.01,
        const int = -1, const std::optional<const cv::Size2i> = std::nullopt);

    TSGenerator<SuperEventSettings::TSGenType>& getTsGeneratorRef()
        {return ts_generator_;}

    void batchedDetectAndDescribeFromEventStream(
        std::vector<std::reference_wrapper<std::vector<cv::KeyPoint>>>&,
        std::vector<std::reference_wrapper<cv::Mat>>&,
        bool = true);

    void correspondencesFromStereoEventStream(
        std::vector<std::vector<cv::KeyPoint>>&,
        bool = true,
        std::optional<float> lowe_ratio = std::nullopt);

    void getVisFrames(std::vector<cv::Mat>&);

    // Constants set in superevent_settings.hpp
    using DescriptorDataType_ = SuperEventSettings::DescriptorDataType;
    static constexpr int kNumInputChannels_{SuperEventSettings::kNumInputChannels};
    static constexpr float kKeypointSize_{SuperEventSettings::kKeypointSize};
    static constexpr int kNMSBoxSize_{SuperEventSettings::kNMSBoxSize};
    static constexpr int kInputDivisor_{SuperEventSettings::kInputDivisor};
    static constexpr int kDescriptorLen_{SuperEventSettings::kDescriptorLen};
    static constexpr float kMaxDescriptorValueRange_{SuperEventSettings::kMaxDescriptorValueRange};
    static constexpr float kDescriptorQuantizationScalingFactor_{SuperEventSettings::kDescriptorQuantizationScalingFactor};

private:
    const cv::Size2i shape_;
    const double detection_threshold_;
    const int max_num_keypoints_;  // -1 for all keypoints
    const int batch_size_;
    const std::optional<EventDownsampleParameters> downsample_parameters_{std::nullopt};
    at::ScalarType inference_dtype_;

    // Time surface generator
    TSGenerator<SuperEventSettings::TSGenType> ts_generator_;

#ifdef SUPEREVENT_USE_SUPERLITE
    // TensorRT inference
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
    c10::cuda::CUDAStream stream_{c10::cuda::getStreamFromPool(true)};
    cudaGraphExec_t cuda_graph_cptrd_;
#else
    // TorchScript inference. The archive is device-independent (loaded onto kDevice), so a single
    // exported file is shipped for all platforms.
    std::optional<torch::jit::Module> module_;
#endif

    // Inference tensors
    torch::Tensor input_mcts_;
    torch::Tensor input_tensor_;
    torch::Tensor output_heatmap_;
    torch::Tensor output_descriptor_grid_;

    void getKeypointsAndDescriptorsFromEventStream(
        std::vector<torch::Tensor>&, std::vector<torch::Tensor>&, bool);
};

EventDownsampleParameters calculateDownsamplingParameters(const cv::Size2i shape_in, const cv::Size2i shape_out);

}  // namespace superevent