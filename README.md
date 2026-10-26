# superevent-runtime

C++ inference library for the event-based keypoint detectors and descriptors **SuperEvent+** and **SuperLitE**, introduced in
[**AERO-VIS: Asynchronous Event-based Real-time Onboard Visual-Inertial SLAM**](https://ethz-mrl.github.io/AERO-VIS/) (RA-L 2026) and based on
[**SuperEvent: Cross-Modal Learning of Event-based Keypoint Detection for SLAM**](https://ethz-mrl.github.io/SuperEvent/) (ICCV 2025).

<div align="center">
    <a href="https://ieeexplore.ieee.org/document/11661676" target="_blank">
    <img src="https://img.shields.io/badge/AERO--VIS-IEEE-blue" alt="AERO-VIS IEEE"></a>
    <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Burkhardt_SuperEvent_Cross-Modal_Learning_of_Event-based_Keypoint_Detection_for_SLAM_ICCV_2025_paper.html" target="_blank">
    <img src="https://img.shields.io/badge/SuperEvent-ICCV-blue" alt="SuperEvent ICCV"></a>
</div>

The library contains everything needed to go from a raw event stream to matched keypoints:
- a GPU time-surface generator building the multi-channel time surfaces (MCTS) the networks take as input,
- inference with pre-exported models, either TensorRT (SuperLitE) or TorchScript (SuperEvent+),
- keypoint extraction (NMS), descriptor sampling and stereo matching,
- readers for recorded event streams (`.csv`, `.h5`, Prophesee `.raw`).

It is used for event-based SLAM in [OKVIS2-X](https://github.com/ethz-mrl/OKVIS2-X).
Training, evaluation and model export code is in the [SuperEvent](https://github.com/ethz-mrl/SuperEvent) repository.

## Models

| Model | Backend | Backbone | Descriptors | Build flag | Files |
| --- | --- | --- | --- | --- | --- |
| SuperLitE (default) | TensorRT, CUDA graph | VGG-lite | 64-d, int8 | `-DUSE_SUPERLITE=ON` | [`model_zoo/onnx/`](model_zoo/onnx/), converted to TensorRT engines on your machine |
| SuperEvent+ | TorchScript (GPU or CPU) | MaxViT | 256-d, float | `-DUSE_SUPERLITE=OFF` | [`model_zoo/torch/`](model_zoo/torch/) |

SuperLitE requires input dimensions divisible by 8, SuperEvent+ by 40. Both models take 8-channel event-count MCTS as input; the shipped SuperLitE models are exported for a batch of 2 cameras (stereo).

## Requirements

- CMake >= 3.18 and a C++17 compiler
- [LibTorch](https://pytorch.org/get-started/locally/) 2.8.0 (a CUDA build for GPU inference, plus the matching CUDA toolkit)
- OpenCV, Boost (filesystem), glog

Optional, but recommended (enabled by default; set the flag in brackets to `OFF` to disable):
- TensorRT 10.11.0.33 for SuperLitE (`-DUSE_SUPERLITE`)
- [OpenEB SoA variant](https://github.com/yannickBurkhardt/openeb-soa) for Prophesee cameras and `.raw` recordings (`-DHAVE_OPENEB`)
- [h5cpp](https://github.com/ess-dmsc/h5cpp) for `.h5` recordings (`-DHAVE_H5CPP`)

For the example: yaml-cpp. For the tests: GoogleTest.

Tested on Ubuntu 22.04 with LibTorch 2.8.0 (CUDA 12.8 and CPU builds), CUDA toolkit 12.6, TensorRT 10.11.0.33 and OpenCV 4.5.4.

## Build

1. **SuperLitE only:** TensorRT engines are specific to the GPU and TensorRT version, so they are built on the target machine from the shipped ONNX models (see [`model_zoo/trt/README.md`](model_zoo/trt/README.md) for custom shapes):
   ```bash
   cd model_zoo/trt
   bash create_trt_models.sh
   ```

2. Build the library:
   ```bash
   export Torch_DIR=/path/to/libtorch
   mkdir build && cd build
   cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_EXAMPLE=ON ..
   cmake --build . --parallel $(nproc)
   ```

| Option | Default | Description |
| --- | --- | --- |
| `USE_GPU` | `ON` | Run on a CUDA GPU. `OFF` runs SuperEvent+ on the CPU (slow) and requires `-DUSE_SUPERLITE=OFF`. |
| `USE_SUPERLITE` | `ON` | Use SuperLitE with TensorRT instead of SuperEvent+ with TorchScript. |
| `HAVE_OPENEB` | `ON` | OpenEB event types and the Prophesee `.raw` reader. |
| `HAVE_H5CPP` | `ON` | The `.h5` reader. |
| `BUILD_EVENT_LOADERS` | `ON` | Build `superevent::event_loaders`. |
| `BUILD_EXAMPLE` | `OFF` | Build the stereo matching example (requires `BUILD_EVENT_LOADERS`). |
| `BUILD_TESTS` | `OFF` | Build the unit tests (`run_tests`) and, with SuperLitE, the TensorRT profiler (`run_profiling`). |
| `SUPEREVENT_TIMING` | `OFF` | Timing of the GPU sections: `OFF`, `BUILTIN` (report via `superevent::report()`) or `OKVIS` (okvis timing report). |

## Library layout

The project exports two targets:

| Target | Headers | Contents |
| --- | --- | --- |
| `superevent::superevent` | `superevent/superevent.hpp`, `superevent/ts_generator.hpp`, ... | Keypoint detector and time-surface generator. Depends only on LibTorch/OpenCV/glog (plus TensorRT for SuperLitE). |
| `superevent::event_loaders` | `superevent/event_loaders.hpp` | Readers for recorded event streams (`.csv`, `.h5`, Prophesee `.raw`). Pulls in H5CPP/OpenEB; link this only if you read from files. |

Public headers are installed under a `superevent/` prefix, so include them as
`#include "superevent/superevent.hpp"` / `#include "superevent/event_loaders.hpp"`. Individual
loaders are also available separately (e.g. `superevent/event_loaders/csv_event_loader.hpp`) if you
want to avoid pulling the HDF5 and Metavision headers into your translation units.

Use the library via `add_subdirectory()` or, after `cmake --install`, via `find_package(superevent)`.
The models (including the TensorRT engines generated in `model_zoo/trt/`) are loaded from the `model_zoo/` folder of the
source tree the library was built from, so keep the source tree in place, also when using an installed library.

## Usage

```cpp
#include "superevent/superevent.hpp"

// Stereo setup: 1280x720 input, 2 cameras, detection threshold, at most 1000 keypoints per camera
superevent::SuperEvent superevent({1280, 720}, 2, 0.01, 1000);
auto& ts_generator = superevent.getTsGeneratorRef();

// For every slice: hand one event chunk per camera to the time-surface generator, then run inference
ts_generator.batchUpdate(event_chunks);  // std::vector<superevent::EventChunkPtr>
ts_generator.freezeTsPreparation(true);
std::vector<std::vector<cv::KeyPoint>> correspondences(2);
superevent.correspondencesFromStereoEventStream(correspondences);
```

Use `batchedDetectAndDescribeFromEventStream()` to get the keypoints and descriptors of each camera instead of stereo matches.
See [`example/src/visualize_stereo_correspondences.cpp`](example/src/visualize_stereo_correspondences.cpp) for a complete program.

## Data format

The example and `superevent::MultiCamEventLoader` read sequences of the following layout:
```
sequence_name
├── cam0
│   └── data.<raw|h5|hdf5|csv|txt>
└── cam1
    └── data.<raw|h5|hdf5|csv|txt>
```
The extensions are probed in the order `.raw`, `.h5`/`.hdf5`, `.csv`/`.txt`.

- **`.csv`/`.txt`:** one event per line as whitespace-separated `t x y p`, with the timestamp `t` in microseconds and the polarity `p` in {0, 1}.
- **`.h5`/`.hdf5`:** [DSEC](https://dsec.ifi.uzh.ch/)-style files with the datasets `events/t` (microseconds), `events/x`, `events/y`, `events/p`, `ms_to_idx` and an optional `t_offset` (microseconds).
- **`.raw`:** a synchronized stereo pair of Prophesee recordings (both cameras must be `.raw`). The `t_offset_us` header field, if present, is applied as time offset.

To read compressed `.h5` files, download the required [HDF5 filter plugins](https://github.com/HDFGroup/hdf5_plugins) and set
```bash
export HDF5_PLUGIN_PATH=~/hdf5_plugins
export LD_LIBRARY_PATH=$HDF5_PLUGIN_PATH:$LD_LIBRARY_PATH
```

## Run the example

Adjust [`example/config.yaml`](example/config.yaml) (image resolution, inference frequency, detection settings) if required, then run from the build directory:
```bash
./visualize_stereo_correspondences ../example/config.yaml /path/to/sequence
```

## Citation

If you find this work useful, please cite:
```bibtex
@article{Burkhardt_2026_RAL,
    title={{AERO-VIS}: Asynchronous Event-based Real-time Onboard Visual-Inertial {SLAM}},
    author={Burkhardt, Yannick and Barbas Laina, Sebasti\'an and Boche, Simon and Frei{\ss}muth, Leonard and Leutenegger, Stefan},
    journal={IEEE Robotics and Automation Letters},
    year={2026}
}
```
```bibtex
@InProceedings{Burkhardt_2025_ICCV,
    author    = {Burkhardt, Yannick and Schaefer, Simon and Leutenegger, Stefan},
    title     = {SuperEvent: Cross-Modal Learning of Event-based Keypoint Detection for SLAM},
    booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
    month     = {October},
    year      = {2025},
    pages     = {8918-8928}
}
```

## License

This project is released under the BSD 3-Clause License, see [LICENSE](LICENSE).
