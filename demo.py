"""Match two images with BNN-EDM.

    python demo.py img0.jpg img1.jpg --ckpt weights/edm_binary_reactnet.ckpt
"""

import argparse

import cv2
import torch

from bnn_edm import EDM, get_config


def load_gray(path, size):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    img = cv2.resize(img, (size, size))
    scale = torch.tensor([w / size, h / size], dtype=torch.float32)
    return torch.from_numpy(img)[None, None].float() / 255.0, scale


def main():
    p = argparse.ArgumentParser()
    p.add_argument("img0")
    p.add_argument("img1")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--size", type=int, default=832, help="must be divisible by 32")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = EDM(get_config())
    if args.ckpt:
        sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("state_dict", sd))
    model.eval().to(device)

    im0, s0 = load_gray(args.img0, args.size)
    im1, s1 = load_gray(args.img1, args.size)
    data = {"image0": im0.to(device), "image1": im1.to(device),
            "scale0": s0[None].to(device), "scale1": s1[None].to(device)}
    with torch.no_grad():
        model(data)

    print(f"{len(data['mkpts0_f'])} matches")
    for a, b, c in list(zip(data["mkpts0_f"], data["mkpts1_f"], data["mconf"]))[:10]:
        print(f"({a[0]:.1f}, {a[1]:.1f}) -> ({b[0]:.1f}, {b[1]:.1f})  conf={c:.3f}")


if __name__ == "__main__":
    main()
