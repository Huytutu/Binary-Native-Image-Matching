# Binary Native Image Matching

A minimal binary neural network (BNN) version of
[EDM](https://github.com/chicleee/EDM), a semi-dense, detector-free image matcher.
This repo holds only the model: training, datasets and evaluation are not included.

## What is binarized

| Part | Precision |
| --- | --- |
| Backbone stem `conv1` (7x7) | fp32 |
| Backbone 3x3 convs (`layer1`–`layer5`, `fine_conv`) | **1-bit weights + 1-bit activations** |
| Neck 1x1 projections `fc32` / `fc16` / `fc8` | **1-bit weights + 1-bit activations** |
| Neck attention gates and depthwise convs | fp32 |
| Coarse matching (dual softmax), fine regression head | fp32 |

Each binary conv follows ReActNet / Bi-Real Net:

```
x -> RSign (learnable bias + sign) -> HardBinaryConv (sign(W) * mean|W|) -> BN
  -> + real-valued shortcut(x) -> RPReLU
```

Binarization is simulated in fp32 with straight-through estimators, so it saves
no time in PyTorch; the saving shows up in binary operations (BOPs) on hardware
that supports 1-bit convolutions. The neck has no attention layers (conv-only).

## Layout

```
bnn_edm/
  binary.py           ReActNet primitives (verbatim) + BinaryConvBlock
  backbone.py         binary ResNet18, outputs 1/8, 1/16, 1/32 + fine features
  neck.py             CIM multi-scale fusion with binary projections
  coarse_matching.py  dual-softmax + top-k coarse matches at 1/8
  fine_matching.py    sub-pixel offset regression (+ RLE flow for training)
  edm.py              full model
  config.py           default config (plain dict)
demo.py               match two images
```

## Usage

```bash
pip install -r requirements.txt
python demo.py img0.jpg img1.jpg --ckpt weights/edm_binary_reactnet.ckpt
```

```python
from bnn_edm import EDM, get_config

model = EDM(get_config()).eval()
data = {"image0": img0, "image1": img1}  # [N, 1, H, W], grayscale in [0, 1], H, W divisible by 32
model(data)
data["mkpts0_f"], data["mkpts1_f"], data["mconf"]
```

Checkpoints are not tracked. Put them in `weights/`. Lightning checkpoints from the
original EDM_binary training code (ReActNet implementation, block dims
`[32, 64, 128, 256, 256]`) load directly with `strict=True`.

For two-stage ReActNet training, stage 1 uses
`get_config(binary={"weight": False})` (binary activations, fp32 weights), and
stage 2 starts from the stage-1 weights with the default config.

## References

- Li et al., *EDM: Efficient Deep Feature Matching*, 2025
- Liu et al., *ReActNet: Towards Precise Binary Neural Network with Generalized Activation Functions*, ECCV 2020
- Liu et al., *Bi-Real Net*, ECCV 2018
- Rastegari et al., *XNOR-Net*, ECCV 2016
