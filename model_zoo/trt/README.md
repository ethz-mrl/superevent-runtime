# Creation of TensorRT models

TensorRT engines are specific to the GPU and TensorRT version they were built with, so they must be created on the host device.  
They are built from the SuperLitE ONNX models provided in [`../onnx/`](../onnx/) and must be named `superevent_<height>x<width>_d64_quant.trt` (static shape) or `superevent_dyn_shapes_d64_quant.trt` (dynamic shapes) to be found by the runtime.
At start-up, the runtime loads the engine whose static shape matches the configured input shape and falls back to the dynamically shaped engine otherwise.

## Bash script to convert all ONNX models to TensorRT engines
```
bash create_trt_models.sh
```

## Create models with custom specifications
### FP16-Quantization with static shape of 240x424 (downsampling of Prophesee resolution by factor of 3)
```
trtexec --onnx="../onnx/superlite_240x424_batch_size_2_float16.onnx" --saveEngine="superevent_240x424_d64_quant.trt" --stronglyTyped
```

### FP16-Quantization with dynamic shapes
```
trtexec --onnx="../onnx/superlite_dyn_shapes_batch_size_2_float16.onnx" --saveEngine="superevent_dyn_shapes_d64_quant.trt" --minShapes=mcts:2x8x160x160 --maxShapes=mcts:2x8x720x1280 --optShapes=mcts:2x8x720x1280 --stronglyTyped --noDataTransfers --useCudaGraph --useSpinWait
```

ONNX models with other resolutions or batch sizes can be exported with the [SuperEvent](https://github.com/ethz-mrl/SuperEvent#export-downstream-c-usage-eg-with-tensorrt) repository.
