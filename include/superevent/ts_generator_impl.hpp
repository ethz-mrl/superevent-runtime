#pragma once

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <opencv2/core.hpp>

#ifdef SUPEREVENT_USE_GPU
#include <cuda_runtime_api.h>
#endif

#include "superevent/superevent_gpu_timing.hpp"

namespace superevent {

template <typename TSGeneratorTemplateType>
TSGenerator<TSGeneratorTemplateType>::TSGenerator(torch::Tensor& ts_out, const torch::Tensor& fixed_quantity,
                                                  const std::array<int, 2>& shape, const int batch_size,
                                                  const std::optional<const EventDownsampleParameters> downsample_parameters)
    : ts_out_{ts_out}
    , shape_{shape}
    , batch_size_{batch_size}
    , num_ts_per_polarity_{static_cast<int>(fixed_quantity.sizes()[0])}
    , delta_t_in_us_int64_{std::is_same<TSGeneratorTemplateType, TSGeneratorType::TimeWindow>::value
        ? (1e6 * fixed_quantity).to(kDevice, torch::kInt64)
            .reshape({1, 1, num_ts_per_polarity_, 1, 1})
            .expand({batch_size_, 1, num_ts_per_polarity_, 1, 1})
        : torch::ones({batch_size_, num_ts_per_polarity_, 1, 1, 1}, dtype(torch::kInt64).device(kDevice))}
    , delta_t_in_us_float_{(delta_t_in_us_int64_).to(torch::kFloat32)}
    , event_count_per_channel_{std::is_same<TSGeneratorTemplateType, TSGeneratorType::EventCount>::value
        ? (shape_[0] * shape_[1] * fixed_quantity
            .to(kDevice, torch::kDouble)).to(torch::kInt64)
        : -torch::ones({num_ts_per_polarity_}, dtype(torch::kInt64).device(kDevice))}
    , downsample_parameters_{downsample_parameters}
    {
        if (shape[0] < 0 || shape[1] < 0) {
            LOG(INFO) << "TSGenerator: Skipping initialization (parameters not yet set).";
            return;
        }

        time_stamps_ = torch::empty({batch_size_, 2, shape_[0], shape_[1]},
                                     torch::TensorOptions().dtype(torch::kInt64).device(kDevice));
        time_stamps_.fill_(-delta_t_in_us_int64_.max());
        t_current_ = torch::zeros({}, torch::TensorOptions().dtype(torch::kInt64).device(kDevice));

        for (int i = 0; i < batch_size; ++i) {
            event_t_inactive_vec_.emplace_back(torch::empty({0},
                torch::dtype(torch::kInt64).device(kDevice)));
            event_x_inactive_vec_.emplace_back(torch::empty({0},
                torch::dtype(torch::kInt).device(kDevice)));
            event_y_inactive_vec_.emplace_back(torch::empty({0},
                torch::dtype(torch::kInt).device(kDevice)));
            event_p_inactive_vec_.emplace_back(torch::empty({0},
                torch::dtype(torch::kInt).device(kDevice)));
        }

        // Preallocate memory
        ts_int64_ = torch::empty({batch_size_, 2, shape_[0], shape_[1]},
            torch::dtype(torch::kInt64).device(kDevice));

        if constexpr (std::is_same<TSGeneratorTemplateType, TSGeneratorType::EventCount>::value) {
            // (B, C, P, H, W)
            ts_int64_exp_ = torch::empty({batch_size_, num_ts_per_polarity_, 2, shape_[0], shape_[1]},
                torch::dtype(torch::kInt64).device(kDevice));
            ts_float_ = torch::empty({batch_size_, num_ts_per_polarity_, 2, shape_[0], shape_[1]},
                torch::dtype(torch::kFloat32).device(kDevice));

            // Create ring buffers for MCTS with fixed event count per channel
            event_t_buffer_vec_ = std::vector<TensorRingBuffer>(batch_size, TensorRingBuffer(event_count_per_channel_.max().item<int64_t>()));
        } else {
            // (B, P, C, H, W)
            ts_int64_exp_ = torch::empty({batch_size_, 2, num_ts_per_polarity_, shape_[0], shape_[1]},
                torch::dtype(torch::kInt64).device(kDevice));
            ts_float_ = torch::empty({batch_size_, 2, num_ts_per_polarity_, shape_[0], shape_[1]},
                torch::dtype(torch::kFloat32).device(kDevice));
        }
    }     

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::singleBatchUpdate(const EventChunkPtr& event_chunk_ptr, int batch_id, std::optional<int64_t> ts_prep_t_us) {
    c10::InferenceMode guard;
    long num_events{static_cast<long>(event_chunk_ptr->ts.size())};

    // Check if no events were received
    if (!num_events) {
        return;
    }

    // Save most recent time stamp; the chunk's timestamps are converted into the external time base
    // first, since that is what ts_prep_t_us and the rebasing offset are expressed in.
    const int64_t t_epoch_offset_us = epochOffsetMicrosec(batch_id);
    const int64_t t_last_event_us = event_chunk_ptr->ts.back() + t_epoch_offset_us;
    int64_t t_current_batch = ts_prep_t_us ? std::min(ts_prep_t_us.value(), t_last_event_us) : t_last_event_us;
    t_current_batch -= t_rebase_us_;
    if (t_current_batch > t_current_.item<int64>()) {
        t_current_.fill_(t_current_batch);
    }

    auto t1 = startMeasureGPUTiming("0.2.1 events to GPU");
    // Convert to tensor
    auto events_t_tensor = torch::from_blob(const_cast<int64_t*>(event_chunk_ptr->ts.data()),
                        {num_events},
                        torch::kInt64);
    auto events_x_tensor = torch::from_blob(const_cast<uint16_t*>(event_chunk_ptr->xs.data()),
                        {num_events},
                        torch::kUInt16);
    auto events_y_tensor = torch::from_blob(const_cast<uint16_t*>(event_chunk_ptr->ys.data()),
                        {num_events},
                        torch::kUInt16);
    auto events_p_tensor = torch::from_blob(const_cast<int16_t*>(event_chunk_ptr->ps.data()),
                        {num_events},
                        torch::kInt16);
    
    // Copy to GPU and parallelize
    events_t_tensor = events_t_tensor.to(kDevice, true);
    events_x_tensor = events_x_tensor.to(kDevice, true).to(torch::kInt);
    events_y_tensor = events_y_tensor.to(kDevice, true).to(torch::kInt);
    events_p_tensor = events_p_tensor.to(kDevice, true).to(torch::kInt);
    stopMeasureGPUTiming(t1);

    if (downsample_parameters_) {
        auto t2 = startMeasureGPUTiming("0.2.2 downsample events");
        // We assume that masking has ocurred before for efficiency
        events_x_tensor.sub_(downsample_parameters_.value().roi[1] + downsample_parameters_.value().shift());
        events_x_tensor.div_(downsample_parameters_.value().divisor, "floor");
        events_y_tensor.sub_(downsample_parameters_.value().roi[0] + downsample_parameters_.value().shift());
        events_y_tensor.div_(downsample_parameters_.value().divisor, "floor");
        stopMeasureGPUTiming(t2);
    }

    auto t3 = startMeasureGPUTiming("0.2.3 filter by timestamp and update active buffer");
    // Bring into the external time base and make time start at zero, in one go
    events_t_tensor -= (t_rebase_us_ - t_epoch_offset_us);

    // Update up to timestamp
    // If not specified, set to max. value -> no filtering
    const int64_t max_active_t_us = ts_prep_t_us ? ts_prep_t_us.value() - t_rebase_us_
                                                 : std::numeric_limits<int64_t>::max();
    const auto num_buffered_events = event_t_inactive_vec_[batch_id].numel();
    if (num_buffered_events > 0) {
        if (event_t_inactive_vec_[batch_id].select(0, 0).item<int64_t>() <= max_active_t_us) {
            if (event_t_inactive_vec_[batch_id].select(0, -1).item<int64_t>() <= max_active_t_us) {
                // Update with all previously received events
                updateActiveBuffer(batch_id, event_t_inactive_vec_[batch_id], event_x_inactive_vec_[batch_id],
                                                event_y_inactive_vec_[batch_id], event_p_inactive_vec_[batch_id]);
                event_t_inactive_vec_[batch_id].resize_(0);
                event_x_inactive_vec_[batch_id].resize_(0);
                event_y_inactive_vec_[batch_id].resize_(0);
                event_p_inactive_vec_[batch_id].resize_(0);
            } else {
                // Split previously received events into before and after given timestamp
                const int64_t split_idx = torch::searchsorted(event_t_inactive_vec_[batch_id], max_active_t_us, 
                                                              /*out_int32=*/false, /*right=*/true).item<int64_t>();
                auto active_events_t_tensor = event_t_inactive_vec_[batch_id].narrow(0, 0, split_idx);
                auto active_events_x_tensor = event_x_inactive_vec_[batch_id].narrow(0, 0, split_idx);
                auto active_events_y_tensor = event_y_inactive_vec_[batch_id].narrow(0, 0, split_idx);
                auto active_events_p_tensor = event_p_inactive_vec_[batch_id].narrow(0, 0, split_idx);
                const int64_t num_inactive_events = num_buffered_events - split_idx;
                auto inactive_events_t_tensor = event_t_inactive_vec_[batch_id].narrow(0, split_idx, num_inactive_events);
                auto inactive_events_x_tensor = event_x_inactive_vec_[batch_id].narrow(0, split_idx, num_inactive_events);
                auto inactive_events_y_tensor = event_y_inactive_vec_[batch_id].narrow(0, split_idx, num_inactive_events);
                auto inactive_events_p_tensor = event_p_inactive_vec_[batch_id].narrow(0, split_idx, num_inactive_events);

                // Add active events to buffer
                updateActiveBuffer(batch_id, active_events_t_tensor, active_events_x_tensor,
                                                active_events_y_tensor, active_events_p_tensor);

                // Update inactive batch
                event_t_inactive_vec_[batch_id] = inactive_events_t_tensor;
                event_x_inactive_vec_[batch_id] = inactive_events_x_tensor;
                event_y_inactive_vec_[batch_id] = inactive_events_y_tensor;
                event_p_inactive_vec_[batch_id] = inactive_events_p_tensor;
            }
        }
    }
    if (num_events > 0) {
        if (events_t_tensor.select(0, 0).item<int64_t>() <= max_active_t_us) {
            if (events_t_tensor.select(0, -1).item<int64_t>() <= max_active_t_us) {
                // Update with all currently received events
                updateActiveBuffer(batch_id, events_t_tensor, events_x_tensor,
                                             events_y_tensor, events_p_tensor);

            } else {
                // Split currently received events into before and and after given timestamp
                const int64_t split_idx = torch::searchsorted(events_t_tensor, max_active_t_us,
                                                              /*out_int32=*/false, /*right=*/true).item<int64_t>();
                auto active_events_t_tensor = events_t_tensor.narrow(0, 0, split_idx);
                auto active_events_x_tensor = events_x_tensor.narrow(0, 0, split_idx);
                auto active_events_y_tensor = events_y_tensor.narrow(0, 0, split_idx);
                auto active_events_p_tensor = events_p_tensor.narrow(0, 0, split_idx);
                const int64_t num_inactive_events = num_events - split_idx;
                auto inactive_events_t_tensor = events_t_tensor.narrow(0, split_idx, num_inactive_events);
                auto inactive_events_x_tensor = events_x_tensor.narrow(0, split_idx, num_inactive_events);
                auto inactive_events_y_tensor = events_y_tensor.narrow(0, split_idx, num_inactive_events);
                auto inactive_events_p_tensor = events_p_tensor.narrow(0, split_idx, num_inactive_events);

                // Add active events to buffer
                updateActiveBuffer(batch_id, active_events_t_tensor, active_events_x_tensor,
                                             active_events_y_tensor, active_events_p_tensor);

                // There must be no earlier events left since they must be older
                event_t_inactive_vec_[batch_id] = inactive_events_t_tensor;
                event_x_inactive_vec_[batch_id] = inactive_events_x_tensor;
                event_y_inactive_vec_[batch_id] = inactive_events_y_tensor;
                event_p_inactive_vec_[batch_id] = inactive_events_p_tensor;
            }
        } else {
            if (event_t_inactive_vec_[batch_id].numel() > 0) {
                // All currently received events are too new -> combine with previously received events
                // This is the only path that copies data
                event_t_inactive_vec_[batch_id] = torch::cat({event_t_inactive_vec_[batch_id], events_t_tensor});
                event_x_inactive_vec_[batch_id] = torch::cat({event_x_inactive_vec_[batch_id], events_x_tensor});
                event_y_inactive_vec_[batch_id] = torch::cat({event_y_inactive_vec_[batch_id], events_y_tensor});
                event_p_inactive_vec_[batch_id] = torch::cat({event_p_inactive_vec_[batch_id], events_p_tensor});
            } else {
                // All currently received events are too new -> add to inactive buffer
                event_t_inactive_vec_[batch_id] = events_t_tensor;
                event_x_inactive_vec_[batch_id] = events_x_tensor;
                event_y_inactive_vec_[batch_id] = events_y_tensor;
                event_p_inactive_vec_[batch_id] = events_p_tensor;
            }
        }
    }
    stopMeasureGPUTiming(t3);
}

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::updateActiveBuffer(const int batch_id,
        torch::Tensor& events_t_tensor, torch::Tensor& events_x_tensor,
        torch::Tensor& events_y_tensor, torch::Tensor& events_p_tensor) {
    // Assing time stamps to the corresponding pixels and polarity
    auto t31 = startMeasureGPUTiming("0.2.3.1 update active buffer");
    auto flat = time_stamps_[batch_id].view(-1);
    auto lin_idx = events_p_tensor * (shape_[0] * shape_[1]) + events_y_tensor * shape_[1] + events_x_tensor;
    flat.scatter_reduce_(0, lin_idx.to(torch::kInt64), events_t_tensor, "amax");  // updates in-place

    if constexpr (std::is_same<TSGeneratorTemplateType, TSGeneratorType::EventCount>::value) {
        // Buffer for event count
        event_t_buffer_vec_[batch_id].update(events_t_tensor);
        torch::Tensor delta_t_in_us_int64_batch = events_t_tensor[-1] - event_t_buffer_vec_[batch_id].index(-event_count_per_channel_);
        delta_t_in_us_int64_[batch_id].copy_(delta_t_in_us_int64_batch.view({num_ts_per_polarity_, 1, 1, 1}));
    }
    stopMeasureGPUTiming(t31);
}

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::batchUpdate(const std::vector<EventChunkPtr>& event_chunk_ptr_vector, std::optional<int64_t> ts_prep_t_us) {
    c10::InferenceMode guard;
    
    // Set first event as time offset to prevent overflow
    if (first_event_) {
        bool have_event{false};
        for (size_t i = 0; i < event_chunk_ptr_vector.size(); ++i) {
            const EventChunkPtr& event_chunk_ptr = event_chunk_ptr_vector[i];
            // An empty chunk is a quiet period for that camera, so skip it rather than reading ts[0]
            if (!event_chunk_ptr || event_chunk_ptr->ts.empty()) {
                continue;
            }
            const int64_t t_first_us = event_chunk_ptr->ts[0] + epochOffsetMicrosec(static_cast<int>(i));
            t_rebase_us_ = have_event ? std::min(t_rebase_us_, t_first_us) : t_first_us;
            have_event = true;
        }
        // Return if there are no events
        if (!have_event) {
            return;
        }
        first_event_ = false;
    }

    int batch_id = 0;
    for (const auto& event_chunk_ptr : event_chunk_ptr_vector) {
        singleBatchUpdate(event_chunk_ptr, batch_id, ts_prep_t_us);
        ++batch_id;
    }

    // Prepare MCTS for inference
    if (!freeze_ts_prep_) {
        auto t4 = startMeasureGPUTiming("0.2.4 Prepare time surface");
        prepareTs();
        stopMeasureGPUTiming(t4);
    }
}

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::batchUpdate(const EventChunkPtr& master_events, const std::vector<EventChunkPtr>& slave_events_vec, std::optional<int64_t> ts_prep_t_us) {
    c10::InferenceMode guard;

    // Set first event as time offset to prevent overflow
    if (first_event_) {
        bool have_event{false};
        // An empty chunk is a quiet period for that camera, so skip it rather than reading ts[0]
        const auto considerFirstEvent = [&](const EventChunkPtr& event_chunk_ptr, int batch_id) {
            if (!event_chunk_ptr || event_chunk_ptr->ts.empty()) {
                return;
            }
            const int64_t t_first_us = event_chunk_ptr->ts[0] + epochOffsetMicrosec(batch_id);
            t_rebase_us_ = have_event ? std::min(t_rebase_us_, t_first_us) : t_first_us;
            have_event = true;
        };
        considerFirstEvent(master_events, 0);
        int batch_id = 0;
        for (const auto& slave_events : slave_events_vec) {
            considerFirstEvent(slave_events, ++batch_id);
        }
        // Return if there are no events
        if (!have_event) {
            return;
        }
        first_event_ = false;
    }

    singleBatchUpdate(master_events, 0, ts_prep_t_us);
    int batch_id = 0;
    for (const auto& slave_events : slave_events_vec) {
        singleBatchUpdate(slave_events, ++batch_id, ts_prep_t_us);
    }

    // Prepare MCTS for inference
    if (!freeze_ts_prep_) {
        auto t4 = startMeasureGPUTiming("0.2.4 Prepare time surface");
        prepareTs();
        stopMeasureGPUTiming(t4);
    }
}

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::setEpochOffsetsMicrosec(const std::vector<int64_t>& t_epoch_offsets_us) {
    if (static_cast<int>(t_epoch_offsets_us.size()) != batch_size_) {
        throw std::runtime_error("TSGenerator::setEpochOffsetsMicrosec() needs one offset per batch, got "
            + std::to_string(t_epoch_offsets_us.size()) + " for a batch size of " + std::to_string(batch_size_) + ".");
    }
    if (!first_event_) {
        throw std::runtime_error("TSGenerator::setEpochOffsetsMicrosec() must be called before the first update, "
            "since the offsets decide which event is the first one all others are rebased against.");
    }
    t_epoch_offsets_us_ = t_epoch_offsets_us;
}

template <typename TSGeneratorTemplateType>
void TSGenerator<TSGeneratorTemplateType>::prepareTs() {
    // Lock mutex to prevent early interence
    std::lock_guard lock(mutex_);

    // Authoritative check, but should be checked before calling this function
    if (freeze_ts_prep_) {
        return;
    }

    c10::InferenceMode guard;

    // Do not overwrite the time surface while the consumer is still reading it. Its inference is
    // enqueued asynchronously on another stream, so this ordering has to be enforced on the device.
#ifdef SUPEREVENT_USE_GPU
    ts_consumed_event_.block(c10::cuda::getCurrentCUDAStream());
#endif

    if constexpr (std::is_same<TSGeneratorTemplateType, TSGeneratorType::EventCount>::value) {
        // Update time window sizes
        delta_t_in_us_float_.copy_(delta_t_in_us_int64_);
    }

    // Calculate time surface in-place
    torch::sub_out(ts_int64_, time_stamps_, t_current_);
    if constexpr (std::is_same<TSGeneratorTemplateType, TSGeneratorType::EventCount>::value) {
        // EventCount type uses channel order (B, C, P, H, W)
        ts_int64_exp_.copy_(ts_int64_.unsqueeze(1).expand({batch_size_, num_ts_per_polarity_, 2, shape_[0], shape_[1]}));
    } else {
        // TimwWindow type uses channel order (B, P, C, H, W)
        ts_int64_exp_.copy_(ts_int64_.unsqueeze(2).expand({batch_size_, 2, num_ts_per_polarity_, shape_[0], shape_[1]}));
    }
    ts_int64_exp_.add_(delta_t_in_us_int64_);
    ts_float_.copy_(ts_int64_exp_);
    ts_float_.relu_();
    ts_float_.div_(delta_t_in_us_float_);
    ts_out_.copy_(ts_float_.reshape({batch_size_, 2 * num_ts_per_polarity_, shape_[0], shape_[1]}));

    // Save time stamp of time surface, in the external time base the caller works in
    ts_time_stamp_us_ = std::max(0L, t_current_.item<int64_t>() + t_rebase_us_);
    ts_updated_ = true;

    // Signal that the time surface writes finihsed, so ts_out_ is ready
#ifdef SUPEREVENT_USE_GPU
    ts_ready_event_.record(c10::cuda::getCurrentCUDAStream());
#endif
}

template <typename TSGeneratorTemplateType>
int64_t TSGenerator<TSGeneratorTemplateType>::freezeTsPreparation(bool new_freeze_ts_prep) {
    // Block until ts is updated if freezing requested
    if (new_freeze_ts_prep && !ts_updated_) {
        LOG(WARNING) << "Freezing SuperEvent input tensor requested without previous update.";
    }
    if (!new_freeze_ts_prep && freeze_ts_prep_) {
        // On unfreeze, keep track if there was an update already
        ts_updated_ = false;
    }
    std::lock_guard lock(mutex_);
    freeze_ts_prep_ = new_freeze_ts_prep;
    return ts_time_stamp_us_;
}

template <typename TSGeneratorTemplateType>
bool TSGenerator<TSGeneratorTemplateType>::isBufferInitialized() const {
    if constexpr (std::is_same<TSGeneratorTemplateType, TSGeneratorType::TimeWindow>::value) {
        // TimeWindow type does not have buffer
        return true;
    }
    return std::all_of(event_t_buffer_vec_.cbegin(), event_t_buffer_vec_.cend(),
        [](const auto& b){ return b.isInitialized(); });
}
}  // namespace superevent