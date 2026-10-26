#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <torch/torch.h>

#ifdef SUPEREVENT_USE_GPU
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAStream.h>
#endif

#include "superevent/event_typedefs.hpp"
#include "superevent/superevent_settings.hpp"
#include "superevent/tensor_ring_buffer.hpp"

namespace superevent{

template <typename TSGeneratorTemplateType>
class TSGenerator {
public:
    TSGenerator(torch::Tensor&, const torch::Tensor&,
                const std::array<int, 2>& = {720, 1280}, const int = 1,
                const std::optional<const EventDownsampleParameters> = std::nullopt);
    void batchUpdate(const std::vector<EventChunkPtr>&, std::optional<int64_t> = std::nullopt);
    void batchUpdate(const EventChunkPtr&, const std::vector<EventChunkPtr>&, std::optional<int64_t> = std::nullopt);
    /// @brief Sets the per-batch offset [us] from the timestamps of the events handed to batchUpdate() to the
    /// external time base the caller works in. Each batch has its own offset, since the recordings of
    /// the individual cameras need not be timestamped relative to the same instant.
    /// @note Must be called before the first update, as the offsets decide which event comes first.
    void setEpochOffsetsMicrosec(const std::vector<int64_t>&);
    /// @return The timestamp [us] of the frozen time surface, in the external time base (see
    /// setEpochOffsetsMicrosec()).
    int64_t freezeTsPreparation(bool);
    bool isTsPrepFrozen() const {return freeze_ts_prep_;}
    bool wasTsUpdated() const {return ts_updated_;}
    std::optional<EventDownsampleParameters> getDownsampleParameters() const {return downsample_parameters_;}
    bool isBufferInitialized() const;
#ifdef SUPEREVENT_USE_GPU
    /// @brief Blocks on @p stream until ts_out_ has been written so it can be consumed
    void blockUntilTsReady(const c10::cuda::CUDAStream& stream) {ts_ready_event_.block(stream);}
    /// @brief Signals on @p stream that the consumer is done reading the time surface, so that the next
    /// preparation may overwrite it
    void recordTsConsumed(const c10::cuda::CUDAStream& stream) {ts_consumed_event_.record(stream);}
#endif

private:
    const std::array<int, 2> shape_;
    const int batch_size_;
    const int num_ts_per_polarity_;
    const std::optional<EventDownsampleParameters> downsample_parameters_{std::nullopt};
    torch::Tensor delta_t_in_us_int64_;
    torch::Tensor delta_t_in_us_float_;
    torch::Tensor event_count_per_channel_;
    std::vector<TensorRingBuffer> event_t_buffer_vec_;
    torch::Tensor time_stamps_;  // microseconds
    bool first_event_ = {true};
    // microseconds, timestamp of the first event (in the external time base) will be deducted from all events
    // to not overflow
    int64_t t_rebase_us_{0};
    // microseconds, per batch; empty until setEpochOffsetsMicrosec() is called, which means no offset at all
    std::vector<int64_t> t_epoch_offsets_us_;
    torch::Tensor t_current_;  // microseconds, most recent time stamp
    int64_t ts_time_stamp_us_{0};  // timestamp of recently generated time surface
    // Written by the producer thread and read lock-free by the consumer (and vice versa for
    // freeze_ts_prep_), so both have to be atomic rather than plain bools.
    std::atomic<bool> ts_updated_{false};
    std::vector<torch::Tensor> event_t_inactive_vec_;
    std::vector<torch::Tensor> event_x_inactive_vec_;
    std::vector<torch::Tensor> event_y_inactive_vec_;
    std::vector<torch::Tensor> event_p_inactive_vec_;
    std::atomic<bool> freeze_ts_prep_{false};

    // Mutex for MCTS memory access
    std::mutex mutex_;

#ifdef SUPEREVENT_USE_GPU
    // Recorded once prepareTs() has issued its writes to ts_out_; see blockUntilTsReady().
    at::cuda::CUDAEvent ts_ready_event_;
    // Recorded once the consumer has read the time surface; see recordTsConsumed().
    at::cuda::CUDAEvent ts_consumed_event_;
#endif

    // Preallocate tensors
    torch::Tensor ts_int64_;
    torch::Tensor ts_int64_exp_;
    torch::Tensor ts_float_;
    torch::Tensor& ts_out_;

    void singleBatchUpdate(const EventChunkPtr&, int = 0, std::optional<int64_t> = std::nullopt);
    /// @brief The batch's offset to the external time base, 0 unless setEpochOffsetsMicrosec() was called.
    inline int64_t epochOffsetMicrosec(int batch_id) const {
        return t_epoch_offsets_us_.empty() ? 0L : t_epoch_offsets_us_[static_cast<size_t>(batch_id)];
    }
    void updateActiveBuffer(const int, torch::Tensor&, torch::Tensor&, torch::Tensor&, torch::Tensor&);
    void prepareTs();
};
}  // namespace superevent

#include "superevent/ts_generator_impl.hpp"
