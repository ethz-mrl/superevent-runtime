#include <fstream>
#include <cassert>
#include <boost/filesystem.hpp>

#ifdef SUPEREVENT_USE_GPU
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#endif

#include "superevent/superevent_gpu_timing.hpp"
#include "superevent/superevent_util_inl.hpp"
#include "superevent/superevent.hpp"

#ifdef SUPEREVENT_USE_SUPERLITE
namespace {
class Logger : public nvinfer1::ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        // suppress info-level messages
        if (severity <= Severity::kWARNING)
            LOG(WARNING) << "[TensorRT] " << msg;
    }
} logger;
}  // namespace
#endif

namespace superevent{

EventDownsampleParameters calculateDownsamplingParameters(const cv::Size2i shape_in, const cv::Size2i shape_out) {
    assert(shape_out.height <= shape_in.height);
    assert(shape_out.width  <= shape_in.width );
    EventDownsampleParameters p{};

    // Step 1: Maximize FOV -> find larges devisior
    p.divisor = 2;
    while (p.divisor * shape_out.height <= shape_in.height
        && p.divisor * shape_out.width  <= shape_in.width) {
            ++p.divisor;
        }
    --p.divisor;

    // Step 2: Calculate ROI in center
    const int crop_px_h = shape_in.height - shape_out.height * p.divisor;
    const int crop_px_w = shape_in.width  - shape_out.width  * p.divisor;
    p.roi[0] = crop_px_h / 2;
    p.roi[1] = crop_px_w / 2;
    p.roi[2] = shape_in.height - crop_px_h / 2 - crop_px_h % 2;
    p.roi[3] = shape_in.width  - crop_px_w / 2 - crop_px_w % 2;
    return p;
}

std::array<int, 2> getTsGeneratorOutputRes(const cv::Size2i shape, const std::optional<const cv::Size2i> optional_shape) {
    if (optional_shape) {
        return {optional_shape.value().height,
                optional_shape.value().width};
    }
    return {shape.height, shape.width};
}

SuperEvent::SuperEvent(const cv::Size2i shape, const int num_cameras, const double detection_threshold,
                       const int max_num_keypoints, const std::optional<const cv::Size2i> downsample_from_input_shape)
    : shape_{shape}
    , detection_threshold_{detection_threshold}
    , max_num_keypoints_{max_num_keypoints}
    , batch_size_{num_cameras}
    , downsample_parameters_{downsample_from_input_shape
                           ? std::make_optional<EventDownsampleParameters>(calculateDownsamplingParameters(downsample_from_input_shape.value(), shape_))
                           : std::nullopt}
    , ts_generator_{input_mcts_, 
                    // Quantity depending on time surface generator type
                    torch::from_blob(
                        const_cast<double*>(SuperEventSettings::kFixedQuantityPerChannelArray.data()), 
                        {SuperEventSettings::kFixedQuantityPerChannelArray.size()}, torch::kFloat64),
                    SuperEventSettings::kDownsamplingByDecimation ?
                        // Downsample before MCTS generation
                        std::array<int, 2>{shape_.height, shape_.width} : 
                        // Downsample after MCTS generation (create full res)
                        getTsGeneratorOutputRes(shape_, downsample_from_input_shape),
                    batch_size_,
                    SuperEventSettings::kDownsamplingByDecimation ?
                        downsample_parameters_ :
                        std::nullopt}
    {

    if (shape_.height < 0 || shape_.width < 0) {
        LOG(INFO) << "SuperEvent: Skipping initialization (parameters not yet set).";
        return;
    }

    if (shape_.height % SuperEventSettings::kInputDivisor != 0 || shape_.width % SuperEventSettings::kInputDivisor != 0) {
        LOG(ERROR)
#ifdef SUPEREVENT_USE_SUPERLITE
                   << "SuperLitE (VGG backbone)"
#else
                   << "SuperEvent+ (MaxViT backbone)"
#endif
                   << " requires the input dimensions to be evenly divisible by a factor of " << SuperEventSettings::kInputDivisor
                   << ". Please construct SuperEvent with a suitable shape, e.g., ["
                   << shape_.width / SuperEventSettings::kInputDivisor * SuperEventSettings::kInputDivisor << ", "
                   << shape_.height / SuperEventSettings::kInputDivisor * SuperEventSettings::kInputDivisor << "], "
                   << "and pass the sensor resolution as downsample_from_input_shape to downsample the event stream "
                   << "automatically (camera intrinsics have to be scaled accordingly).";
        throw std::runtime_error("Given MCTS shape [" + std::to_string(shape_.width) + ", " + std::to_string(shape_.height)
                               + "] is not evenly divisible by " + std::to_string(SuperEventSettings::kInputDivisor)
                               + " required by SuperEvent.");
    }

    // Get path of model
    boost::filesystem::path superevent_cpp_file_path(__FILE__);
    std::string model_path = superevent_cpp_file_path.parent_path().parent_path().string() + "/model_zoo/";
#ifdef SUPEREVENT_USE_SUPERLITE
    std::string model_name = "trt/superevent_" + std::to_string(shape_.height) + "x" + std::to_string(shape_.width) + "_d64_quant.trt";
    // Check if model with static shapes was generated
    if (!boost::filesystem::exists(model_path + model_name)) {
        LOG(WARNING) << "TensorRT model with static shape "  + std::to_string(shape_.height) + "x" + std::to_string(shape_.width) + " has not been pre-generated. "
                     << "Using model with dynamic shapes instead. For maximum performance, it is recommended to generate a statically shaped model.";
        model_name = "trt/superevent_dyn_shapes_d64_quant.trt";
    }
    inference_dtype_ = torch::kFloat16;
    
#else
    // TorchScript archives are device-independent, so one shipped file serves CPU and CUDA alike.
    const std::string model_name = "torch/superevent_d256_fp32.pt";
    if (!boost::filesystem::exists(model_path + model_name)) {
        throw std::runtime_error("Model path " + model_path + model_name + " does not exist. "
                                 "The TorchScript model ships in model_zoo/torch/ of the superevent-runtime source tree, "
                                 "which has to stay in place after building.");
    }
    inference_dtype_ = torch::kFloat32;
#endif
    model_path += model_name;

    // Set inference mode
    c10::InferenceMode mode;

    // Allocate tensors
    output_heatmap_ = torch::empty({batch_size_, shape_.height, shape_.width},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice));
    output_descriptor_grid_ = torch::empty({batch_size_, kDescriptorLen_, shape_.height / 8, shape_.width / 8},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice));

#ifdef SUPEREVENT_USE_SUPERLITE
    // Allocate input tensor
    input_mcts_ = torch::empty({batch_size_, kNumInputChannels_, shape_.height, shape_.width},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice), torch::MemoryFormat::Contiguous);
    input_tensor_ = input_mcts_;

    // Initialize TensorRT
    runtime_.reset(nvinfer1::createInferRuntime(logger));
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file) {
        LOG(ERROR) << "Please create TensorRT engine for your machine as described in model_zoo/trt/README.md.";
        throw std::runtime_error("Failed to open model file: " + model_path);
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> modelData(size);
    if (!file.read(modelData.data(), size)) {
        throw std::runtime_error("Failed to read model file: " + model_path);
    }

    engine_.reset(runtime_->deserializeCudaEngine(modelData.data(), modelData.size()));
    if (!engine_) {
        throw std::runtime_error("Failed to deserialize TensorRT engine " + model_path + ". Engines are specific to "
                                 "the GPU and TensorRT version, see model_zoo/trt/README.md to re-create it.");
    }
    context_.reset(engine_->createExecutionContext());
    if (!context_) {
        throw std::runtime_error("Failed to create TensorRT execution context for " + model_path + ".");
    }
    LOG(INFO) << "Loaded event detection and description network from " << model_path;

    // Set CUDA stream guard
    c10::cuda::CUDAStreamGuard guard(stream_);

    // Set tensor properties
    context_->setInputShape("mcts", nvinfer1::Dims{4, {batch_size_, kNumInputChannels_, shape_.height, shape_.width}});
    context_->setTensorAddress("mcts", input_mcts_.data_ptr());
    context_->setTensorAddress("keypoint_map", output_heatmap_.data_ptr());
    context_->setTensorAddress("descriptor_grid", output_descriptor_grid_.data_ptr());

    // Capture CUDA graph
    cudaGraph_t graph;
    cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal);

    // Inference for graph capture
    bool success = context_->enqueueV3(stream_.stream());
    assert(success && "TensorRT Inference failed.");
    
    // End capture
    cudaError_t end_err = cudaStreamEndCapture(stream_, &graph);
    if (end_err != cudaSuccess) {
        throw std::runtime_error(std::string("EndCapture failed: ") + cudaGetErrorString(end_err));
    }
    LOG(INFO) << "CUDA graph captured.";

    // Instantiate graph
    cudaGraphInstantiate(&cuda_graph_cptrd_, graph, 0);

#else
    // Allocate input tensor
    const std::array<int, 2> mcts_res = getTsGeneratorOutputRes(shape_, downsample_from_input_shape);
    input_mcts_ = torch::empty({batch_size_, kNumInputChannels_ ,mcts_res[0], mcts_res[1]},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice), torch::MemoryFormat::Contiguous);

    module_.emplace(torch::jit::load(model_path, kDevice));
    module_->eval();
    LOG(INFO) << "Loaded event detection and description network from " << model_path;
#endif

    LOG(INFO) << "Warming up network...";
    for (int i=0; i<10; ++i) {
#ifdef SUPEREVENT_USE_SUPERLITE
        // Replay captured stream
        cudaGraphLaunch(cuda_graph_cptrd_, stream_ );
        cudaStreamSynchronize(stream_.stream());
#else
        auto warmup_input = torch::rand({batch_size_, kNumInputChannels_, shape_.height, shape_.width},
            torch::TensorOptions().dtype(inference_dtype_).device(kDevice));
        output_heatmap_ = module_->forward({warmup_input}).toTuple()->elements()[0].toTensor();
#endif
        if (output_heatmap_.index({0, 0, 0}).item<float>() > 1.f) {
            LOG(FATAL) << "This will never be printed but should prevent the compiler to optimize out the warm-up.";
        }
    }
    LOG(INFO) << "Warming up done!";
}

void SuperEvent::getKeypointsAndDescriptorsFromEventStream(
        std::vector<torch::Tensor>& keypoints_tensor_vector_gpu,
        std::vector<torch::Tensor>& descriptors_tensor_vector_gpu,
        bool unfreeze_input) {
    
#ifdef SUPEREVENT_USE_SUPERLITE
    // All related operations on CUDA must be on this guarded thread
    c10::cuda::CUDAStreamGuard guard(stream_);
#endif
    // Set inference mode
    c10::InferenceMode mode;

#ifdef SUPEREVENT_USE_GPU
    ts_generator_.blockUntilTsReady(c10::cuda::getCurrentCUDAStream());
#endif

    // MCTS downsampling if required
    bool mcts_downsampled = false;
    if constexpr (!SuperEventSettings::kDownsamplingByDecimation) {
        if (downsample_parameters_) {
            // Downsampling with median pooling to reduce noise
            input_tensor_ = input_mcts_.narrow(2, downsample_parameters_.value().roi[0], 
                                                downsample_parameters_.value().roi[2] - downsample_parameters_.value().roi[0])
                                    .narrow(3, downsample_parameters_.value().roi[1],
                                                downsample_parameters_.value().roi[3] - downsample_parameters_.value().roi[1]);
            input_tensor_ = medianPool2d(input_tensor_, downsample_parameters_.value().divisor);
            mcts_downsampled = true;
        }
    }
    if (!mcts_downsampled) {
        input_tensor_ = input_mcts_;
    }

    // Inference
    auto t1 = startMeasureGPUTiming("1.1.1 Inference");
#ifdef SUPEREVENT_USE_SUPERLITE
    cudaGraphLaunch(cuda_graph_cptrd_, stream_);
#else
    const auto outputs = module_->forward({input_tensor_}).toTuple();
    output_heatmap_ = outputs->elements()[0].toTensor();
    output_descriptor_grid_ = outputs->elements()[1].toTensor();
#endif
    stopMeasureGPUTiming(t1);

    // Signal that the inference above has read the time surface, so the next preparation overwrites it
#ifdef SUPEREVENT_USE_GPU
    ts_generator_.recordTsConsumed(c10::cuda::getCurrentCUDAStream());
#endif

    // Unfreeze input time surface generation (for next iter) unless we still need it for visualization
    if (unfreeze_input) {
        ts_generator_.freezeTsPreparation(false);
    }

    // Select keypoints
    auto t2 = startMeasureGPUTiming("1.1.2 NMS");
    nmsFast(output_heatmap_, keypoints_tensor_vector_gpu, detection_threshold_, max_num_keypoints_, kNMSBoxSize_);
    stopMeasureGPUTiming(t2);

    // Loop over batch
    for (int batch_id=0; batch_id<batch_size_; ++batch_id) {

        // Interpolate descriptors grid at keypoints
        auto t3 = startMeasureGPUTiming("1.1.3 Descriptor interpolation");
        interpolateDescGrid(
            output_descriptor_grid_.index({batch_id}),
            keypoints_tensor_vector_gpu[batch_id], shape_,
            descriptors_tensor_vector_gpu[batch_id]);
        stopMeasureGPUTiming(t3);
    }
}

void SuperEvent::batchedDetectAndDescribeFromEventStream(
        std::vector<std::reference_wrapper<std::vector<cv::KeyPoint>>>& keypoints_refs_vector,
        std::vector<std::reference_wrapper<cv::Mat>>& descriptors_vector,
        bool unfreeze_input) {

#ifdef SUPEREVENT_USE_SUPERLITE
    // All related operations on CUDA must be on this guarded thread
    c10::cuda::CUDAStreamGuard guard(stream_);
#endif

    // Set inference mode
    c10::InferenceMode mode;

    // Run SuperEvent inference and post-processing
    std::vector<torch::Tensor> keypoints_tensor_vector_gpu(batch_size_);
    std::vector<torch::Tensor> descriptors_tensor_vector_gpu(batch_size_);
    getKeypointsAndDescriptorsFromEventStream(
        keypoints_tensor_vector_gpu,
        descriptors_tensor_vector_gpu,
        unfreeze_input);

    for (int batch_id=0; batch_id<batch_size_; ++batch_id) {
        descriptors_tensor_vector_gpu[batch_id] = descriptors_tensor_vector_gpu[batch_id].permute({1, 0});  // channels last

        // Assign keypoints
        auto t4 = startMeasureGPUTiming("1.1.4 Keypoint conversion");
        torch::Tensor keypoints_tensor_cpu = keypoints_tensor_vector_gpu[batch_id].to(torch::kCPU, torch::kFloat32);
        keypoints_tensor_cpu = keypoints_tensor_cpu.index({torch::indexing::Slice(), torch::tensor({1, 0})});
        const int num_keypoints = keypoints_tensor_vector_gpu[batch_id].sizes()[0];
        keypoints_refs_vector[batch_id].get().clear();
        keypoints_refs_vector[batch_id].get().resize(num_keypoints);
        for(int i=0; i < num_keypoints; ++i) {
            auto kp = keypoints_tensor_cpu[i];
            keypoints_refs_vector[batch_id].get()[i] = cv::KeyPoint(
                cv::Point(*(kp.data_ptr<float>()), *(kp.data_ptr<float>() + 1)),
                kKeypointSize_);
        }
        stopMeasureGPUTiming(t4);

        auto t5 = startMeasureGPUTiming("1.1.5 Descriptor quantization");
#ifdef SUPEREVENT_USE_SUPERLITE
        // Convert values to char and copy to CPU
        assert(torch::all(descriptors_tensor_vector_gpu[batch_id] >= -1.f).item<bool>() && torch::all(descriptors_tensor_vector_gpu[batch_id] <= 1.f).item<bool>() && "Floats in input tensor not normalized.");
        descriptors_tensor_vector_gpu[batch_id].mul_(kDescriptorQuantizationScalingFactor_).round_();
        descriptors_tensor_vector_gpu[batch_id].clip_(-kMaxDescriptorValueRange_, kMaxDescriptorValueRange_);
        descriptors_tensor_vector_gpu[batch_id] = descriptors_tensor_vector_gpu[batch_id].to(torch::kCPU, torch::kInt8, /*non_blocking=*/false, /*copy=*/false, torch::MemoryFormat::Contiguous);
        
        // Create cv::Mat
        descriptors_vector[batch_id].get().create(num_keypoints, sizeof(DescriptorDataType_) * kDescriptorLen_, CV_8SC1);
#else
        // Copy to CPU and create cv::Mat
        descriptors_tensor_vector_gpu[batch_id] = descriptors_tensor_vector_gpu[batch_id].to(torch::TensorOptions().device(torch::kCPU),
            /*non_blocking=*/false, /*copy=*/false, torch::MemoryFormat::Contiguous).contiguous(); // .contiguous() required for CPU builds
        descriptors_vector[batch_id].get().create(num_keypoints, kDescriptorLen_, CV_32FC1);
#endif
        stopMeasureGPUTiming(t5);

        // Create cv::Mat
        auto t6 = startMeasureGPUTiming("1.1.6 Descriptor conversion");
        assert(descriptors_tensor_vector_gpu[batch_id].is_contiguous() && "Descriptors tensor is not contiguous, we cannot copy the raw data!");
        std::memcpy(descriptors_vector[batch_id].get().data,
                    descriptors_tensor_vector_gpu[batch_id].data_ptr<DescriptorDataType_>(),
                    num_keypoints * kDescriptorLen_ * sizeof(DescriptorDataType_));
        stopMeasureGPUTiming(t6);
    }
}

void SuperEvent::correspondencesFromStereoEventStream(
        std::vector<std::vector<cv::KeyPoint>>& keypoints_vector,
        bool unfreeze_input, std::optional<float> lowe_ratio) {

#ifdef SUPEREVENT_USE_SUPERLITE
    // All related operations on CUDA must be on this guarded thread
    c10::cuda::CUDAStreamGuard guard(stream_);
#endif

    // Set inference mode
    c10::InferenceMode mode;

    // Run SuperEvent inference and post-processing
    std::vector<torch::Tensor> keypoints_tensor_vector_gpu(batch_size_);
    std::vector<torch::Tensor> descriptors_tensor_vector_gpu(batch_size_);
    getKeypointsAndDescriptorsFromEventStream(
        keypoints_tensor_vector_gpu,
        descriptors_tensor_vector_gpu,
        unfreeze_input);

    // A single keypoint cannot be matched unambiguously, so anything below two is treated as no
    // detections (see matchKeypoints()).
    bool no_detections = std::any_of(
        keypoints_tensor_vector_gpu.begin(),
        keypoints_tensor_vector_gpu.end(),
        [](const torch::Tensor& t) {
            return t.size(0) < 2;
        }
    );
    if (!no_detections) {
        matchKeypoints(keypoints_tensor_vector_gpu, descriptors_tensor_vector_gpu, lowe_ratio);
    }
    if (keypoints_tensor_vector_gpu[0].numel() == 0) { return; }

    for (int batch_id=0; batch_id<batch_size_; ++batch_id) {
        // Assign keypoints
        auto t4 = startMeasureGPUTiming("1.1.4 Keypoint conversion");
        torch::Tensor keypoints_tensor_cpu = keypoints_tensor_vector_gpu[batch_id].to(torch::kCPU, torch::kFloat32);
        keypoints_tensor_cpu = keypoints_tensor_cpu.index({torch::indexing::Slice(), torch::tensor({1, 0})});
        const int num_keypoints = keypoints_tensor_vector_gpu[batch_id].sizes()[0];
        keypoints_vector[batch_id].clear();
        keypoints_vector[batch_id].resize(num_keypoints);
        for(int i=0; i < num_keypoints; ++i) {
            auto kp = keypoints_tensor_cpu[i];
            keypoints_vector[batch_id][i] = cv::KeyPoint(
                cv::Point(*(kp.data_ptr<float>()), *(kp.data_ptr<float>() + 1)),
                kKeypointSize_);
        }
    }
}

void SuperEvent::getVisFrames(std::vector<cv::Mat>& vis_frame_vector) {
    // Get two channels of MCTS
    torch::Tensor ts_vis = input_tensor_.index({torch::indexing::Slice(torch::indexing::None), torch::indexing::Slice(4, 6)});
    ts_vis = (ts_vis * 255.f).clamp(0, 255)
        .to(torch::kCPU, torch::kUInt8, /*non_blocking=*/false, /*copy=*/false, torch::MemoryFormat::Contiguous);

    // Unfreeze ts_generator update
    ts_generator_.freezeTsPreparation(false);

    // Build frame for visualization
    const size_t num_pixels = static_cast<size_t>(shape_.height * shape_.width);
    uint8_t* ts_vis_data_ptr = ts_vis.data_ptr<uint8_t>();
    for (int batch_id=0; batch_id<batch_size_; ++batch_id) {
        std::vector<cv::Mat> ts_vis_bgr(3);
        ts_vis_bgr[0] = cv::Mat(shape_.height, shape_.width, CV_8UC1, ts_vis_data_ptr + 2 * batch_id * num_pixels);
        ts_vis_bgr[1] = cv::Mat::zeros(shape_.height, shape_.width, CV_8UC1);
        ts_vis_bgr[2] = cv::Mat(shape_.height, shape_.width, CV_8UC1, ts_vis_data_ptr + (2 * batch_id + 1) * num_pixels);
        cv::merge(ts_vis_bgr, vis_frame_vector[static_cast<size_t>(batch_id)]);
    }
}

}  // namespace superevent
