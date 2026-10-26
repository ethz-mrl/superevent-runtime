#!/bin/bash
set -e

script_path="$(dirname -- "${BASH_SOURCE[0]}")"

# Only SuperLitE models are converted: the runtime loads TensorRT engines as superevent_<shape>_d64_quant.trt.
for onnx_model in "${script_path}"/../onnx/superlite_*.onnx; do
    if [[ $onnx_model =~ ([0-9]+x[0-9]+) ]]; then
        shape="${BASH_REMATCH[1]}"
        echo "Converting onnx model $(basename "${onnx_model}") with resolution ${shape}."
        trtexec --onnx="${onnx_model}" --saveEngine="${script_path}/superevent_${shape}_d64_quant.trt" --stronglyTyped
    elif [[ $onnx_model =~ (_dyn_shapes_) ]]; then
        echo "Converting onnx model $(basename "${onnx_model}") with dynamic shapes."
        trtexec --onnx="${onnx_model}" --saveEngine="${script_path}/superevent_dyn_shapes_d64_quant.trt" --minShapes=mcts:2x8x160x160 --maxShapes=mcts:2x8x720x1280 --optShapes=mcts:2x8x720x1280 --stronglyTyped --noDataTransfers --useCudaGraph --useSpinWait
    else
        echo "No resolution or '_dyn_shapes_' detected for onnx model $(basename "${onnx_model}"). Skipping."
        exit 1
    fi
done
