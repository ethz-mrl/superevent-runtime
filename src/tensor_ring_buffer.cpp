#include "superevent/tensor_ring_buffer.hpp"

namespace superevent{
    
TensorRingBuffer::TensorRingBuffer(int64_t ring_buffer_size)
    : ring_buffer_size_{ring_buffer_size}
    , buffer_{torch::zeros({ring_buffer_size_}, torch::dtype(torch::kInt64).device(kDevice))}
    , start_idx_{0}
    {}

TensorRingBuffer::TensorRingBuffer(const TensorRingBuffer& other)
    : ring_buffer_size_{other.ring_buffer_size_}
    , buffer_{other.buffer_.clone()}   // deep copy
    , start_idx_{other.start_idx_}
{}


void TensorRingBuffer::update(const torch::Tensor& in_tensor) {
    int64_t num_events = in_tensor.sizes()[0];
    if (num_events >= ring_buffer_size_) {
        buffer_.copy_(in_tensor.slice(0, num_events - ring_buffer_size_, num_events));
        start_idx_ = 0;
        initialized_ = true;
        return;
    }

    int64_t end_idx = start_idx_ + num_events;
    if (end_idx < ring_buffer_size_) {
        buffer_.slice(0, start_idx_, end_idx).copy_(in_tensor);
    } else {
        end_idx -= ring_buffer_size_;
        int64_t in_tensor_split_idx = num_events - end_idx;
        buffer_.slice(0, start_idx_, ring_buffer_size_).copy_(in_tensor.slice(0, 0, in_tensor_split_idx));
        buffer_.slice(0, 0, end_idx).copy_(in_tensor.slice(0, in_tensor_split_idx, num_events));
        initialized_ = true;
    }
    start_idx_ = end_idx;
}

torch::Tensor TensorRingBuffer::index(const torch::Tensor& idx) {
    return buffer_.index({idx + start_idx_});
}
}  // namespace superevent