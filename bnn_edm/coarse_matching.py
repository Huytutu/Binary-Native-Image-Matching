import torch
import torch.nn as nn
import torch.nn.functional as F

INF = 1e9


class CoarseMatching(nn.Module):
    """Dual-softmax matching on 1/8 features, then top-k row maxima."""

    def __init__(self, config):
        super().__init__()
        self.temperature = config["coarse"]["dsmax_temperature"]
        self.ds_opt = config["coarse"]["ds_opt"]
        self.topk = config["coarse"]["topk"]

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """feat_c0: [N, L, C], feat_c1: [N, S, C], masks: [N, L] / [N, S]."""
        feat_c0 = feat_c0 / feat_c0.shape[-1] ** 0.5
        feat_c1 = feat_c1 / feat_c1.shape[-1] ** 0.5
        sim = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
        if mask_c0 is not None:
            sim = sim.masked_fill(~(mask_c0[..., None] * mask_c1[:, None]).bool(), -INF)

        if not self.training and self.ds_opt:
            # exp + L1-normalize == softmax, without the max-subtraction pass
            sim = torch.exp(sim)
            conf = F.normalize(sim, p=1, dim=1) * F.normalize(sim, p=1, dim=2)
        else:
            conf = F.softmax(sim, 1) * F.softmax(sim, 2)
        data["conf_matrix"] = conf
        self.select(data)
        return conf

    @torch.no_grad()
    def select(self, data):
        conf = data["conf_matrix"]
        row_max_val, row_max_idx = conf.max(dim=2)
        k = self.topk
        if k == -1 or k > row_max_val.shape[-1]:
            k = row_max_val.shape[-1]
        _, topk_idx = torch.topk(row_max_val, k)

        b_ids = torch.arange(conf.shape[0], device=conf.device).repeat_interleave(k)
        i_ids = topk_idx.flatten()
        j_ids = row_max_idx[b_ids, i_ids]

        scale = data["hw0_i"][0] / data["hw0_c"][0]
        scale0 = scale * data["scale0"][b_ids] if "scale0" in data else scale
        scale1 = scale * data["scale1"][b_ids] if "scale1" in data else scale
        w0, w1 = data["hw0_c"][1], data["hw1_c"][1]
        mkpts0_c = torch.stack([i_ids % w0, i_ids // w0], dim=1) * scale0
        mkpts1_c = torch.stack([j_ids % w1, j_ids // w1], dim=1) * scale1

        data.update({
            "mconf": conf[b_ids, i_ids, j_ids],
            "mkpts0_c": mkpts0_c,
            "mkpts1_c": mkpts1_c,
            "b_ids": b_ids,
            "i_ids": i_ids,
            "j_ids": j_ids,
        })
