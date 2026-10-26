#pragma once

#include <stdint.h>
#include <cassert>

#ifdef __ARM_NEON__
#include <arm_neon.h>
#else
#include <immintrin.h>
#include <nmmintrin.h>
#endif

#include <opencv2/opencv.hpp>

#include <torch/nn/options/pooling.h>

#include "superevent/superevent.hpp"

namespace superevent{

__inline__ void nmsFast(torch::Tensor& score_heatmap, std::vector<torch::Tensor>& kpts_ret_vector, const double detection_threshold, const int top_k=-1, const int nms_box_size=5) {
    int batch_size = score_heatmap.sizes()[0];
    kpts_ret_vector.reserve(batch_size);

    // Local NMS
    torch::Tensor nms_mask = score_heatmap >=
        torch::max_pool2d(score_heatmap, nms_box_size, 1, /*int*/ nms_box_size / 2);

    // Apply mask
    score_heatmap *= nms_mask;

    // Get keypoint indeces
    torch::Tensor kpts_ret = torch::nonzero(score_heatmap > detection_threshold);
    
    // Split up and loop over all batches
    for (int batch_id=0; batch_id<batch_size; ++batch_id) {
        // Filter keypoints by batch id
        torch::Tensor kp_ret_batch = kpts_ret.index({"...", torch::indexing::Slice(1, torch::indexing::None)});
        kp_ret_batch = kp_ret_batch.index({kpts_ret.select(-1, 0) == batch_id});

        if (top_k > 0 && top_k < kp_ret_batch.sizes()[0]) {
            torch::Tensor scores = score_heatmap.index({batch_id, kp_ret_batch.index({"...", 0}), kp_ret_batch.index({"...", 1})});
            torch::Tensor topk_idxs = std::get<1>(torch::topk(scores, top_k));
            kp_ret_batch = kp_ret_batch.index({topk_idxs});
        }

        kpts_ret_vector[batch_id] = kp_ret_batch;
    }
}

__inline__ void pixelToNormalized(const torch::Tensor& kpts, const cv::Size2i& shape, const caffe2::TypeMeta& ret_dtype, torch::Tensor& norm_kpts) {
    norm_kpts = kpts.to(ret_dtype);
    norm_kpts.index({"...", 0}) = (norm_kpts.index({"...", 0}) + 0.5) / shape.height * 2.0 - 1.0;
    norm_kpts.index({"...", 1}) = (norm_kpts.index({"...", 1}) + 0.5) / shape.width * 2.0 - 1.0;
}

__inline__ void interpolateDescGrid(const torch::Tensor& desc_grid, const torch::Tensor& kpts, const cv::Size2i& shape, torch::Tensor& descriptors) {
    torch::Tensor norm_kpts;
    pixelToNormalized(kpts, shape, desc_grid.dtype(), norm_kpts);
    norm_kpts = norm_kpts.unsqueeze_(0).unsqueeze_(0).flip(-1);
    descriptors = torch::nn::functional::grid_sample(desc_grid.unsqueeze(0), norm_kpts, 
        torch::nn::functional::GridSampleFuncOptions().mode(torch::kBilinear).padding_mode(torch::kBorder).align_corners(false));
    descriptors.squeeze_(-2);
    descriptors = torch::nn::functional::normalize(descriptors, 
        torch::nn::functional::NormalizeFuncOptions().p(2.0).dim(1));
    descriptors.squeeze_(0);
}

__inline__ void matchKeypoints(
        std::vector<torch::Tensor>& keypoints_tensor_vector_gpu,
        std::vector<torch::Tensor>& descriptors_tensor_vector_gpu,
        std::optional<float> lowe_ratio = std::nullopt) {
    assert(descriptors_tensor_vector_gpu.size() == 2 && "Only stereo matching is supported.");

    // The ratio test below needs a second-best match per keypoint, so topk(k=2) requires at least
    // two keypoints per image (it throws "selected index k out of range" otherwise). A single
    // detection cannot be matched unambiguously anyway: report no matches.
    if (keypoints_tensor_vector_gpu[0].size(0) < 2 || keypoints_tensor_vector_gpu[1].size(0) < 2) {
        keypoints_tensor_vector_gpu[0] = keypoints_tensor_vector_gpu[0].slice(0, 0, 0);
        keypoints_tensor_vector_gpu[1] = keypoints_tensor_vector_gpu[1].slice(0, 0, 0);
        return;
    }

    // Descriptors are [desc_length, num_keypoints]
    auto similarity_matrix = torch::mm(descriptors_tensor_vector_gpu[0].t(), descriptors_tensor_vector_gpu[1]);

    // Select best matches
    auto [top2_scores_01, top2_indices_01] = torch::topk(similarity_matrix, /*k=*/2, /*dim=*/1);
    auto [top2_scores_10, top2_indices_10] = torch::topk(similarity_matrix, /*k=*/2, /*dim=*/0);
    auto match_indices_01 = top2_indices_01.select(1, 0);
    auto match_indices_10 = top2_indices_10.select(0, 0);

    torch::Tensor valid_ratio_01 =
        torch::ones({match_indices_01.size(0)}, match_indices_01.options().dtype(torch::kBool));
    if (lowe_ratio) {
        // Lowe's ratio test. The descriptors are L2-normalized, so for the cosine similarity s the
        // squared Euclidean distance is d^2 = 2 * (1 - s), i.e. (1 - s) is a *squared* distance. Lowe's
        // criterion d0 / d1 < r therefore has to be compared against r^2 here -- using r directly would
        // silently implement a ratio of sqrt(r), admitting far more ambiguous matches.
        const float ratio_threshold = lowe_ratio.value() * lowe_ratio.value();
        valid_ratio_01 = (1.f - top2_scores_01.select(1, 0)) < ratio_threshold * (1.f - top2_scores_01.select(1, 1));
    }

    // Find mutual matches
    torch::Tensor mutual_mask = match_indices_10.index({match_indices_01})
        == torch::arange(match_indices_01.sizes()[0], match_indices_01.options());

    // Select corresponding keypoints
    auto valid_mask = mutual_mask & valid_ratio_01;
    keypoints_tensor_vector_gpu[0] = keypoints_tensor_vector_gpu[0].index({valid_mask});
    keypoints_tensor_vector_gpu[1] = keypoints_tensor_vector_gpu[1].index({match_indices_01.index({valid_mask})});
}

// Uses Radtan distortion model by default
__inline__ torch::Tensor precomputeUndistortionMap(const cv::Size2i shape,
    const cv::Mat K, const cv::Mat D, torch::Device device, bool use_fisheye=false) {
    int width = shape.width;
    int height = shape.height;

    // 2. Build a flat list of every pixel coordinate (Distorted Space)
    // cv::undistortPoints expects an array of shape (N, 1, 2)
    std::vector<cv::Point2f> distorted_pixels;
    distorted_pixels.reserve(width * height);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            distorted_pixels.push_back(cv::Point2f(static_cast<float>(x), static_cast<float>(y)));
        }
    }

    // Compute exact undistorted locations for every pixel. The two distortion models interpret
    // D differently, so dispatch on the declared model: passing fisheye (equidistant)
    // coefficients to the radial-tangential undistortion silently mis-corrects by several pixels
    // towards the image border.
    std::vector<cv::Point2f> undistorted_pixels;
    if (use_fisheye) {
        if (D.total() != 4) {
            throw std::runtime_error("The equidistant (fisheye) distortion model requires exactly 4 "
                "coefficients (k1, k2, k3, k4), got " + std::to_string(D.total()) + ".");
        }
        cv::fisheye::undistortPoints(distorted_pixels, undistorted_pixels, K, D,
            cv::Mat(), K);
    } else {
        cv::undistortPoints(distorted_pixels, undistorted_pixels, K, D, cv::Mat(), K);
    }

    // 4. Wrap back into a PyTorch Tensor
    auto options_cpu = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    
    // Create a flat tensor from the vector memory, then clone to take ownership
    torch::Tensor flat_map = torch::from_blob(undistorted_pixels.data(), {height * width, 2}, options_cpu).clone();
    
    // Reshape from flat list back to an image grid shape: [H, W, 2]
    torch::Tensor map_absolute = flat_map.view({height, width, 2});

    // 5. Transfer to target device (GPU)
    map_absolute = map_absolute.to(device);

    return map_absolute.unsqueeze(0).permute({0, 3, 1, 2}); // [1, 2, H, W] -> ready for gridSample
}

__inline__ torch::Tensor undistortPoints(const cv::Size2i& shape, const torch::Tensor& undistortMap, const torch::Tensor& kp_tensor) {
    // Query the absolute map using grid_sample
    // Because grid_sample expects a normalized [-1, 1] map, we must normalize 
    // the source coordinates (kp_tensor), sample from the absolute map, and read the absolute results.
    auto kp_norm_x = (kp_tensor.select(-1, 0) / (shape.width - 1.0f)) * 2.0f - 1.0f;
    auto kp_norm_y = (kp_tensor.select(-1, 1) / (shape.height - 1.0f)) * 2.0f - 1.0f;
    auto grid_pts = torch::stack({kp_norm_x, kp_norm_y}, -1).unsqueeze(0).unsqueeze(0); // [1, 1, N, 2]

    namespace F = torch::nn::functional;
    auto sampled_pts = F::grid_sample(
        undistortMap, 
        grid_pts, 
        F::GridSampleFuncOptions()
            .mode(torch::kBilinear)
            .padding_mode(torch::kBorder) // Border replication for sub-pixel edge points
            .align_corners(true)
    );

    // Reshape back to [N, 2]
    return sampled_pts.squeeze(2).permute({0, 2, 1}).squeeze(0);
}

// x: (N, C, H, W)
// kernel: window size (k x k), stride = k, no padding
// discards pixels that does not fit stride
__inline__ torch::Tensor medianPool2d(torch::Tensor x, int64_t k) {
    TORCH_CHECK(x.dim() == 4, "Input must be NCHW");
    TORCH_CHECK(x.size(2) % k == 0 && x.size(3) % k == 0,
            "medianPool2d requires H and W divisible by k");

    // Extract non-overlapping windows
    x = x.unfold(2, k, k).unfold(3, k, k);
    // Shape: (N, C, H/k, W/k, k, k)

    x = x.contiguous().view({x.size(0), x.size(1),
                             x.size(2), x.size(3), -1});

    // Median over kernel elements
    return std::get<0>(x.median(-1));
}

// ------------------
// Distance functions
// ------------------
#ifdef __ARM_NEON__

__inline__ int32_t dot_product_int8(const int8_t* a, const int8_t* b) {  // neon
    int32x4_t sum_vec = vdupq_n_s32(0); // Vectorized accumulator

    for (int i = 0; i < SuperEvent::kDescriptorLen_; i += 16) {
        // Load 16 int8 elements from each array
        int8x16_t va = vld1q_s8(&a[i]);
        int8x16_t vb = vld1q_s8(&b[i]);

        // Split into 8-element int8 vectors, convert to int16
        int16x8_t va_lo = vmovl_s8(vget_low_s8(va));   // int8 -> int16
        int16x8_t vb_lo = vmovl_s8(vget_low_s8(vb));
        int16x8_t va_hi = vmovl_s8(vget_high_s8(va));
        int16x8_t vb_hi = vmovl_s8(vget_high_s8(vb));

        // Multiply int16s to get int32 results
        int32x4_t prod_lo = vmull_s16(vget_low_s16(va_lo), vget_low_s16(vb_lo));
        prod_lo = vmlal_s16(prod_lo, vget_high_s16(va_lo), vget_high_s16(vb_lo));

        int32x4_t prod_hi = vmull_s16(vget_low_s16(va_hi), vget_low_s16(vb_hi));
        prod_hi = vmlal_s16(prod_hi, vget_high_s16(va_hi), vget_high_s16(vb_hi));

        // Accumulate
        sum_vec = vaddq_s32(sum_vec, prod_lo);
        sum_vec = vaddq_s32(sum_vec, prod_hi);
    }

    // Horizontal add the 4 lanes of sum_vec
    int32x2_t sum_pair = vadd_s32(vget_low_s32(sum_vec), vget_high_s32(sum_vec));
    int32_t sum = vget_lane_s32(sum_pair, 0) + vget_lane_s32(sum_pair, 1);

    return sum;
}

#else

#pragma GCC push_options
#pragma GCC target("avx2")

__inline__ int32_t dot_product_int8(const int8_t* a, const int8_t* b) {  // avx2
    __m256i sum32 = _mm256_setzero_si256();

    for (int i = 0; i < SuperEvent::kDescriptorLen_; i += 32) {
        // Load 32 bytes
        __m256i va = _mm256_loadu_si256((const __m256i*)&a[i]);
        __m256i vb = _mm256_loadu_si256((const __m256i*)&b[i]);

        // Low 16 elements → int16
        __m128i va_lo = _mm256_castsi256_si128(va);
        __m128i vb_lo = _mm256_castsi256_si128(vb);
        __m256i va_lo16 = _mm256_cvtepi8_epi16(va_lo);
        __m256i vb_lo16 = _mm256_cvtepi8_epi16(vb_lo);

        // Multiply → int32
        __m256i prod_lo32 = _mm256_madd_epi16(va_lo16, vb_lo16);

        // High 16 elements → int16
        __m128i va_hi = _mm256_extracti128_si256(va, 1);
        __m128i vb_hi = _mm256_extracti128_si256(vb, 1);
        __m256i va_hi16 = _mm256_cvtepi8_epi16(va_hi);
        __m256i vb_hi16 = _mm256_cvtepi8_epi16(vb_hi);

        __m256i prod_hi32 = _mm256_madd_epi16(va_hi16, vb_hi16);

        // Accumulate
        sum32 = _mm256_add_epi32(sum32, prod_lo32);
        sum32 = _mm256_add_epi32(sum32, prod_hi32);
    }

    // Horizontal sum of 8 int32 lanes
    __m128i sum128 = _mm_add_epi32(_mm256_castsi256_si128(sum32),
                                   _mm256_extracti128_si256(sum32, 1));
    sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    sum128 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 4));

    return _mm_cvtsi128_si32(sum128);
}

#pragma GCC pop_options

#endif

// Implementation of 1 - (a.T * b.T) / (||a||*||b||)
constexpr double kInvQuantizationFactorSquared{1.0 / static_cast<double>(SuperEvent::kDescriptorQuantizationScalingFactor_ * 
                                                                         SuperEvent::kDescriptorQuantizationScalingFactor_)};
__inline__ double cos_distance(const int8_t* a, const int8_t* b) {
    return std::max(1.0 - (static_cast<double>(dot_product_int8(a, b)) * kInvQuantizationFactorSquared), 0.);
}

__inline__ double cos_distance(const float* a, const float* b) {
    float sum = 0;
    for (int i = 0; i < SuperEvent::kDescriptorLen_; ++i) {
        sum += a[i] * b[i];
    }
    return static_cast<double>(1.0 - sum);
}

__inline__ double cos_distance(const uint8_t* a, const uint8_t* b) {
    if constexpr (std::is_same<SuperEvent::DescriptorDataType_, int8_t>::value) {
        return cos_distance(reinterpret_cast<const int8_t*>(a),
                            reinterpret_cast<const int8_t*>(b));
    } else if constexpr (std::is_same<SuperEvent::DescriptorDataType_, float>::value) {
        return cos_distance(reinterpret_cast<const float*>(a),
                            reinterpret_cast<const float*>(b));
    } else {
        throw std::runtime_error("No distance implemenation for type SuperEvent::DescriptorDataType_ (set in superevent.hpp).");
    }
}
}  // namespace superevent