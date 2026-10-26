#pragma once

#include <torch/torch.h>

#include "superevent/superevent_settings.hpp"

namespace superevent{

class TensorRingBuffer {
public:
    TensorRingBuffer(int64_t);
    // Only allow deep copies
    TensorRingBuffer(const TensorRingBuffer&);
    TensorRingBuffer& operator=(const TensorRingBuffer&) = delete;

    void update(const torch::Tensor&);
    torch::Tensor index(const torch::Tensor&);
    bool isInitialized() const {return initialized_;}

private:
    const int64_t ring_buffer_size_;
    torch::Tensor buffer_;
    int64_t start_idx_;
    bool initialized_{false};
};
}  // namespace superevent