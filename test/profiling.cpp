
#include <boost/filesystem.hpp>
#include <functional>
#include <fstream>
#include <cassert>

#include <opencv2/core.hpp>
#include <torch/torch.h>

#include <NvInfer.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>

#include <torch/torch.h>

#include "superevent/superevent_util_inl.hpp"
#include "superevent/superevent_settings.hpp"

using namespace nvinfer1;

class Logger : public ILogger
{
    void log(Severity severity, const char* msg) noexcept override
    {
        // suppress info-level messages
        if (severity <= Severity::kWARNING)
            std::cerr << "[TensorRT] " << msg << "\n";
    }
} logger;

int profileSuperEvent() {
    std::cout << "Started SuperEvent Profiler\n";

    constexpr int h = 240;
    constexpr int w = 400;
    constexpr int c = 8;
    constexpr int b = 2;
    constexpr int desc_len = 64;
    at::ScalarType inference_dtype_ = torch::kFloat16;
    constexpr c10::DeviceType kDevice {c10::kCUDA};

    // TensorRT inference
    std::unique_ptr<IRuntime> runtime_;
    std::unique_ptr<ICudaEngine> engine_;
    std::unique_ptr<IExecutionContext> context_;
    c10::cuda::CUDAStream stream_{c10::cuda::getStreamFromPool(true)};
    cudaGraphExec_t cuda_graph_cptrd_;

    // Inference tensors
    torch::Tensor input_mcts_;
    torch::Tensor input_tensor_;
    torch::Tensor output_heatmap_;
    torch::Tensor output_descriptor_grid_;

    // Get path of model (the model zoo of the source tree, like the library itself)
    boost::filesystem::path profiling_cpp_file_path(__FILE__);
    std::string model_path = profiling_cpp_file_path.parent_path().parent_path().string() + "/model_zoo/";
    std::string model_name = "trt/superevent_" + std::to_string(h) + "x" + std::to_string(w) + "_d64_quant.trt";
    // Check if model with static shapes was generated
    if (!boost::filesystem::exists(model_path + model_name)) {
        std::cerr << "TensorRT model with static shape "  + std::to_string(h) + "x" + std::to_string(w) + " has not been pre-generated. "
                     << "Using model with dynamic shapes instead. For maximum performance, it is recommended to generate a statically shaped model.\n";
        model_name = "trt/superevent_dyn_shapes_d64_quant.trt";
    }
    model_path += model_name;

    std::cout << "Loaded model from " << model_path << "\n";

    // Set inference mode
    c10::InferenceMode mode;

    // Allocate tensors
    output_heatmap_ = torch::empty({b, h, w},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice));
    output_descriptor_grid_ = torch::empty({b, desc_len, h / 8, w / 8},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice));

    // Allocate input tensor
    input_mcts_ = torch::empty({b, c, h, w},
        torch::TensorOptions().dtype(inference_dtype_).device(kDevice), torch::MemoryFormat::Contiguous);
    input_tensor_ = input_mcts_;

    // Initialize TensorRT
    runtime_.reset(createInferRuntime(logger));
    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Please create TensorRT engine for your machine as described in model_zoo/trt/README.md.\n";
        throw std::runtime_error("Failed to open model file: " + model_path);
    }

    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);

    std::vector<char> modelData(size);
    if (!file.read(modelData.data(), size)) {
        throw std::runtime_error("Failed to read model file: " + model_path);
    }

    engine_.reset(runtime_->deserializeCudaEngine(modelData.data(), modelData.size()));
    assert(engine_ && "Failed to initialize.");
    context_.reset(engine_->createExecutionContext());
    assert(context_ && "Failed to initialize.");
    std::cout << "Loaded event detection and description network from " << model_path << "\n";

    // Set CUDA stream guard
    c10::cuda::CUDAStreamGuard guard(stream_);

    // Set tensor properties
    context_->setInputShape("mcts", Dims{4, {b, c, h, w}});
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
    std::cout << "CUDA graph captured.\n";

    // Instantiate graph
    cudaGraphInstantiate(&cuda_graph_cptrd_, graph, 0);

    std::cout << "Warming up network...\n";
    for (int i=0; i<100; ++i) {
        torch::rand_out(input_mcts_, {b, c, h, w});

        // Replay captured stream
        cudaGraphLaunch(cuda_graph_cptrd_, stream_ );
        cudaStreamSynchronize(stream_.stream());
        if (output_heatmap_.index({0, 0, 0}).item<float>() > 1.f) {
            std::cerr << "This will never be printed but should prevent the compiler to optimize out the warm-up.\n";
        }
    }
    std::cout << "Warming up done!\n";

    // 1. Pre-generate your random input outside the timed loop
    torch::rand_out(input_mcts_, {b, c, h, w});

    // 2. Create CUDA events for pure GPU timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    std::cout << "Start profiling...\n";

    // Record start event
    cudaEventRecord(start, stream_.stream());

    for (int i = 0; i < 10000; ++i) { // 10k runs is plenty for a stable average
        // Replay captured stream (No data generation here!)
        cudaGraphLaunch(cuda_graph_cptrd_, stream_);
    }

    // Record stop event
    cudaEventRecord(stop, stream_.stream());

    // Wait for the entire batch of 10k runs to finish on the GPU
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    std::cout << "Profiling done\n";
    std::cout << "Average Inference Time: " << (milliseconds / 10000.0) << " ms\n";

    // Cleanup
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}

int main(int, const char*[]) {
    profileSuperEvent();
}