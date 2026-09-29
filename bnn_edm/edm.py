import torch
import torch.nn as nn

from .backbone import ResNet18
from .coarse_matching import CoarseMatching
from .fine_matching import FineMatching
from .neck import CIM


class EDM(nn.Module):
    """Binary EDM: 1-bit ResNet18 backbone + CIM neck, coarse dual-softmax, fine regression."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.bi_directional_refine = config["fine"]["bi_directional_refine"]
        self.backbone = ResNet18(config)
        self.neck = CIM(config)
        self.coarse_matching = CoarseMatching(config)
        self.fine_matching = FineMatching(config)

    def forward(self, data):
        """
        data: {
            'image0': [N, 1, H, W], 'image1': [N, 1, H, W] (grayscale in [0, 1]),
            'mask0', 'mask1' (optional): [N, H/8, W/8], 0 marks padding,
        }
        Adds 'mkpts0_f', 'mkpts1_f', 'mconf', 'm_bids' (and intermediates) to data.
        """
        data.update({
            "bs": data["image0"].size(0),
            "hw0_i": data["image0"].shape[2:],
            "hw1_i": data["image1"].shape[2:],
        })

        # 1. Features
        if data["hw0_i"] == data["hw1_i"]:
            f8, f16, f32, f_fine = self.backbone(torch.cat([data["image0"], data["image1"]]))
            ms_feats = f8, f16, f32
            feat_f0, feat_f1 = f_fine.chunk(2)
        else:
            *ms0, feat_f0 = self.backbone(data["image0"])
            *ms1, feat_f1 = self.backbone(data["image1"])
            ms_feats = (*ms0, *ms1)

        # 2. Multi-scale fusion
        feat_c0, feat_c1 = self.neck(ms_feats)
        data.update({"hw0_c": feat_c0.shape[2:], "hw1_c": feat_c1.shape[2:]})
        feat_c0, feat_c1, feat_f0, feat_f1 = (
            t.flatten(2).transpose(1, 2) for t in (feat_c0, feat_c1, feat_f0, feat_f1))

        # 3. Coarse matching
        mask_c0 = mask_c1 = None
        if "mask0" in data:
            mask_c0 = data["mask0"].flatten(1)
            mask_c1 = data["mask1"].flatten(1)
        self.coarse_matching(feat_c0, feat_c1, data, mask_c0, mask_c1)

        # 4. Fine matching on the selected coarse cells
        bs, b, i, j = data["bs"], data["b_ids"], data["i_ids"], data["j_ids"]
        feat_f0 = feat_f0[b, i].reshape(bs, -1, feat_f0.shape[-1])
        feat_f1 = feat_f1[b, j].reshape(bs, -1, feat_f1.shape[-1])
        feat_c0 = feat_c0[b, i].reshape(bs, -1, feat_c0.shape[-1])
        feat_c1 = feat_c1[b, j].reshape(bs, -1, feat_c1.shape[-1])

        if self.bi_directional_refine:
            self.fine_matching(
                torch.cat([feat_f0, feat_f1], dim=1), torch.cat([feat_f1, feat_f0], dim=1),
                torch.cat([feat_c0, feat_c1], dim=1), torch.cat([feat_c1, feat_c0], dim=1),
                data)
        else:
            self.fine_matching(feat_f0, feat_f1, feat_c0, feat_c1, data)
        return data

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Accepts Lightning checkpoints (strips the 'matcher.' prefix)."""
        state_dict = {k.replace("matcher.", "", 1) if k.startswith("matcher.") else k: v
                      for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, *args, **kwargs)
