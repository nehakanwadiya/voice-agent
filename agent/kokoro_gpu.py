"""Make Kokoro's ONNX model run fully on the GPU.

The model has one STFT node (a short-time Fourier transform: 20-sample
frames, step 5, Hann window). ONNX Runtime has no GPU kernel for STFT, so
every phrase stopped on the CPU for it and copied data back and forth
(about 140 ms per phrase, a third of the voice time).

An STFT with a fixed window is just a 1-D convolution whose 22 filters are
the windowed cosine and sine waves of the 11 frequencies, so we replace the
node with Reshape -> Conv -> Reshape -> Transpose, which all run on the GPU.
The result is the same up to float rounding (checked in tests at load).
"""
from pathlib import Path

import numpy as np


def convert(src: Path, dst: Path):
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    consts = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    stft = [n for n in graph.node if n.op_type == "STFT"]
    assert len(stft) == 1, f"expected one STFT node, found {len(stft)}"
    node = stft[0]
    signal, step, window, length = node.input
    step, window, n = int(consts[step]), consts[window].astype(np.float64), int(consts[length])
    assert window.shape == (n,)
    onesided = next((a.i for a in node.attribute if a.name == "onesided"), 1)
    assert onesided == 1
    bins = n // 2 + 1

    # Filters: real part w[t]*cos(2*pi*k*t/n), imaginary part -w[t]*sin(2*pi*k*t/n).
    k, t = np.arange(bins)[:, None], np.arange(n)[None, :]
    angle = 2 * np.pi * k * t / n
    weight = np.concatenate([window * np.cos(angle), -window * np.sin(angle)])
    weight = weight[:, None, :].astype(np.float32)          # [2*bins, 1, n]

    p = node.name.replace("/", "_") + "_conv"
    out = node.output[0]
    graph.initializer.extend([
        numpy_helper.from_array(weight, p + "_w"),
        numpy_helper.from_array(np.array([0, 1, -1], np.int64), p + "_in_shape"),
        numpy_helper.from_array(np.array([0, 2, bins, -1], np.int64), p + "_out_shape"),
    ])
    new_nodes = [
        helper.make_node("Reshape", [signal, p + "_in_shape"], [p + "_x"]),         # [B, 1, L]
        helper.make_node("Conv", [p + "_x", p + "_w"], [p + "_y"], strides=[step]),  # [B, 2*bins, F]
        helper.make_node("Reshape", [p + "_y", p + "_out_shape"], [p + "_z"]),      # [B, 2, bins, F]
        helper.make_node("Transpose", [p + "_z"], [out], perm=[0, 3, 2, 1]),        # [B, F, bins, 2]
    ]
    index = list(graph.node).index(node)
    graph.node.remove(node)
    for i, new in enumerate(new_nodes):
        graph.node.insert(index + i, new)
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
