// Compile time settings for SuperEvent library
#pragma once

#include <array>
#include <type_traits>

#include <c10/core/DeviceType.h>  // c10::DeviceType, c10::kCPU/kCUDA/kMPS

namespace superevent{

// Implemented Time-Surface-Generator types
namespace TSGeneratorType {
struct TimeWindow {};
struct EventCount {};
}  // namespace TSGeneratorType

namespace SuperEventSettings {
/////////////////////////
// Adjustable settings //
/////////////////////////

using TSGenType = superevent::TSGeneratorType::EventCount;  // Define TSGeneratorType

// Only required for TSGenType = TimeWindow
static constexpr std::array<double, 5> kTimeWindowDurationUsArray{0.001, 0.003, 0.01, 0.03, 0.1};
// Only required for TSGenType = EventCount
static constexpr std::array<double, 4> kEventCountPerPixelArray{0.03, 0.1, 0.3, 1.0};

static constexpr float kKeypointSize{12.0f};  // Set size of keypoints to same value as for BRSIK (12)
static constexpr int kNMSBoxSize{5};  // Size of local neighborhood for non-maximum-surpression
#ifdef SUPEREVENT_USE_SUPERLITE
static constexpr bool kDownsamplingByDecimation{true};  // ROI/loader keeps one pixel per block
static constexpr int kInputDivisor{8};  // Pixel length of one grid cell side (input dims must be evenly devisible by this number)
static constexpr int kDescriptorLen{64};  // Number of values per descriptor
static constexpr float kMaxDescriptorValueRange{127.f};  // Max. absolute values before overflow in descriptor
static constexpr float kDescriptorQuantizationScalingFactor{209.f};  // Scaling for quanized values (calibration required)
using DescriptorDataType = int8_t;
#else
static constexpr bool kDownsamplingByDecimation{false};  // Median pooling over the whole block
static constexpr int kInputDivisor{40};
static constexpr int kDescriptorLen{256};
static constexpr float kMaxDescriptorValueRange{1.f};
static constexpr float kDescriptorQuantizationScalingFactor{1.f};
using DescriptorDataType = float;
#endif

/////////////////////////

// For TSGenType check
template <typename>
inline constexpr bool always_false = false;

// Set fixed quantity of TSGenerator depending in its type
template <typename TSGenTemplateType>
constexpr auto makeFixedQuantityPerChannelArray() {
    if constexpr (std::is_same<TSGenTemplateType, TSGeneratorType::TimeWindow>::value) {
        return kTimeWindowDurationUsArray;
    } else if constexpr (std::is_same<TSGenTemplateType, TSGeneratorType::EventCount>::value) {
        return kEventCountPerPixelArray;
    }
    else { 
        static_assert(always_false<TSGenTemplateType>, "Unsupported TSGenType.");
    }
}

static constexpr auto kFixedQuantityPerChannelArray{
    makeFixedQuantityPerChannelArray<TSGenType>()};
static constexpr int kNumInputChannels{2 * kFixedQuantityPerChannelArray.size()};

}  // namespace SuperEventSettings

// Detect if GPU is available
#ifdef SUPEREVENT_USE_GPU
#ifdef SUPEREVENT_USE_MPS
constexpr c10::DeviceType kDevice {c10::kMPS};
#else
constexpr c10::DeviceType kDevice {c10::kCUDA};
#endif
#else
constexpr c10::DeviceType kDevice {c10::kCPU};
#endif

}  // namespace superevent