<h1 align="center">Binary-Native Image Matching: A 1-bit Variant of EDM</h1>

<p align="center">
  <a href="https://github.com/Huytutu/Binary-Native-Image-Matching"><img src="https://img.shields.io/badge/GitHub-Code-black" alt="GitHub Code"></a>
  <img src="https://img.shields.io/badge/Python-3.10+-blue" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.0+-ee4c2c" alt="PyTorch">
  <img src="https://img.shields.io/badge/Precision-1--bit%20conv-orange" alt="1-bit">
</p>

<p align="center"><b>Huy Nguyen</b></p>

## Overview

### Abstract

A minimal binary neural network (BNN) version of [EDM](https://github.com/chicleee/EDM), a semi-dense,
detector-free image matcher. Most 3×3 convolutions in the backbone and the 1×1 neck projections use 1-bit weights
and 1-bit activations, following ReActNet / Bi-Real Net. This repository holds the **model only**: training,
datasets and evaluation are not included.

## Highlights

- **1-bit convolutions** in the backbone (`layer1`–`layer5`, `fine_conv`) and neck projections (`fc32`/`fc16`/`fc8`).
- **Full precision where it matters:** stem conv, attention gates, depthwise convs, dual-softmax coarse matching and
  the fine regression head stay fp32.
- **Drop-in API:** one `EDM(get_config())` call, plus a CLI demo.
- **Two-stage training hook:** `get_config(binary={"weight": False})` gives the stage-1 model.

## What is binarized

| Part | Precision |
| --- | --- |
| Backbone stem `conv1` (7×7) | fp32 |
| Backbone 3×3 convs (`layer1`–`layer5`, `fine_conv`) | **1-bit weights + 1-bit activations** |
| Neck 1×1 projections `fc32` / `fc16` / `fc8` | **1-bit weights + 1-bit activations** |
| Neck attention gates and depthwise convs | fp32 |
| Coarse matching (dual softmax), fine regression head | fp32 |

Each binary conv follows ReActNet / Bi-Real Net:

```text
x -> RSign (learnable bias + sign) -> HardBinaryConv (sign(W) * mean|W|) -> BN
  -> + real-valued shortcut(x) -> RPReLU
```

Binarization is simulated in fp32 with straight-through estimators, so it saves **no wall-clock time in PyTorch**;
the saving appears as binary operations (BOPs) on hardware with 1-bit convolutions. The neck is conv-only.

## Usage

### Install

```bash
git clone https://github.com/Huytutu/Binary-Native-Image-Matching.git && cd Binary-Native-Image-Matching
pip install -r requirements.txt
```

### Demo

```bash
python demo.py img0.jpg img1.jpg --ckpt weights/edm_binary_reactnet.ckpt
```

### Python API

```python
from bnn_edm import EDM, get_config

model = EDM(get_config()).eval()
data = {"image0": img0, "image1": img1}  # [N, 1, H, W], grayscale in [0, 1], H, W divisible by 32
model(data)
data["mkpts0_f"], data["mkpts1_f"], data["mconf"]
```

### Checkpoints

Checkpoints are not tracked; put them in `weights/`. Lightning checkpoints from the original EDM_binary training
code (ReActNet implementation, block dims `[32, 64, 128, 256, 256]`) load directly with `strict=True`.

For two-stage ReActNet training, stage 1 uses `get_config(binary={"weight": False})` (binary activations, fp32
weights); stage 2 starts from the stage-1 weights with the default config.

## Repository Layout

```text
.
├── bnn_edm/
│   ├── binary.py           # ReActNet primitives (verbatim) + BinaryConvBlock
│   ├── backbone.py         # binary ResNet18, outputs 1/8, 1/16, 1/32 + fine features
│   ├── neck.py             # CIM multi-scale fusion with binary projections
│   ├── coarse_matching.py  # dual-softmax + top-k coarse matches at 1/8
│   ├── fine_matching.py    # sub-pixel offset regression (+ RLE flow for training)
│   ├── edm.py              # full model
│   └── config.py           # default config (plain dict)
├── demo.py                 # match two images
└── requirements.txt
```

## Notes

- No accuracy or BOP numbers are reported here; add them once they come from a reproducible evaluation.

## Acknowledgements and References

- Li et al., *EDM: Efficient Deep Feature Matching*, 2025
- Liu et al., *ReActNet: Towards Precise Binary Neural Network with Generalized Activation Functions*, ECCV 2020
- Liu et al., *Bi-Real Net*, ECCV 2018
- Rastegari et al., *XNOR-Net*, ECCV 2016
