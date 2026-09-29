import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions


class Conv1d_BN_Act(nn.Sequential):
    def __init__(self, a, b, act=None, drop=None):
        super().__init__()
        self.add_module("c", nn.Conv1d(a, b, 1, bias=False))
        bn = nn.BatchNorm1d(b)
        nn.init.constant_(bn.weight, 1)
        nn.init.constant_(bn.bias, 0)
        self.add_module("bn", bn)
        if act is not None:
            self.add_module("a", act)
        if drop is not None:
            self.add_module("d", nn.Dropout(drop))


class RealNVP(nn.Module):
    """Flow prior for the RLE fine loss (from mmpose's RLE implementation)."""

    @staticmethod
    def get_scale_net(channel):
        return nn.Sequential(
            nn.Linear(2, channel), nn.GELU(),
            nn.Linear(channel, channel), nn.GELU(),
            nn.Linear(channel, 2), nn.Tanh(),
        )

    @staticmethod
    def get_trans_net(channel):
        return nn.Sequential(
            nn.Linear(2, channel), nn.GELU(),
            nn.Linear(channel, channel), nn.GELU(),
            nn.Linear(channel, 2),
        )

    def __init__(self, channel=64):
        super().__init__()
        self.register_buffer("loc", torch.zeros(2))
        self.register_buffer("cov", torch.eye(2))
        self.register_buffer("mask", torch.tensor([[0, 1], [1, 0]] * 3, dtype=torch.float32))
        self.s = nn.ModuleList([self.get_scale_net(channel) for _ in range(len(self.mask))])
        self.t = nn.ModuleList([self.get_trans_net(channel) for _ in range(len(self.mask))])
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)

    def backward_p(self, x):
        log_det_jacob, z = x.new_zeros(x.shape[0]), x
        for i in reversed(range(len(self.t))):
            z_ = self.mask[i] * z
            s = self.s[i](z_) * (1 - self.mask[i])
            t = self.t[i](z_) * (1 - self.mask[i])
            z = (1 - self.mask[i]) * (z - t) * torch.exp(-s) + z_
            log_det_jacob -= s.sum(dim=1)
        return z, log_det_jacob

    def log_prob(self, x):
        z, log_det = self.backward_p(x)
        prior = distributions.MultivariateNormal(self.loc, self.cov)
        return prior.log_prob(z) + log_det


def soft_argmax(x):
    idx = torch.arange(x.shape[1], device=x.device, dtype=x.dtype)
    return (F.softmax(x, dim=1) * idx).sum(dim=1, keepdim=True)


class FineMatching(nn.Module):
    """Regresses a sub-pixel offset (and uncertainty) for each coarse match.

    Each axis is a soft-argmax over coord_length + 1 bins in [-0.5, 0.5] of a
    coarse cell, plus one sigma logit.
    """

    def __init__(self, config):
        super().__init__()
        d = config["backbone"]["block_dims"][-1]
        drop = config["fine"]["droprate"]
        self.local_resolution = config["local_resolution"]
        self.coord_length = config["fine"]["coord_length"]
        self.bi_directional_refine = config["fine"]["bi_directional_refine"]
        self.sigma_selection = config["fine"]["sigma_selection"]
        self.sigma_thr = config["fine"]["sigma_thr"]
        self.mconf_thr = config["coarse"]["mconf_thr"]
        self.border_rm = config["coarse"]["border_rm"] * self.local_resolution

        def block(c):
            return Conv1d_BN_Act(c, c, act=nn.GELU(), drop=drop)

        def head():
            return nn.Sequential(block(2 * d), nn.Conv1d(2 * d, self.coord_length + 2, 1))

        self.query_encoder = nn.Sequential(block(d), block(d))
        self.reference_encoder = nn.Sequential(block(d), block(d))
        self.merge_qr = nn.Sequential(block(2 * d), block(2 * d))
        self.x_head = head()
        self.y_head = head()
        self.flow = RealNVP()

        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, feat_f0, feat_f1, feat_c0, feat_c1, data):
        """All feats [N, K, C]; with bi-directional refine K covers both directions."""
        q = self.query_encoder((feat_f0 + feat_c0).transpose(1, 2))
        r = self.reference_encoder((feat_f1 + feat_c1).transpose(1, 2))
        out = self.merge_qr(torch.cat([q, r], dim=1))
        x = self.x_head(out).transpose(1, 2)
        y = self.y_head(out).transpose(1, 2)

        def flat(t):
            # [N, K, L+2] -> [N*K, L+2], keeping all 0->1 rows before all 1->0 rows
            parts = t.chunk(2, dim=1) if self.bi_directional_refine else (t,)
            return torch.cat([p.reshape(-1, self.coord_length + 2) for p in parts])

        x, y = flat(x), flat(y)
        coord = torch.cat([
            soft_argmax(x[:, :-1]) / self.coord_length - 0.5,
            soft_argmax(y[:, :-1]) / self.coord_length - 0.5,
        ], dim=1)
        sigma = torch.cat([x[:, -1:].sigmoid(), y[:, -1:].sigmoid()], dim=1)
        data.update({"pred_coord": coord, "pred_score": 1.0 - sigma.mean(dim=-1)})

        if data.get("target_uv") is not None:  # RLE loss terms for training
            mask = data["target_uv_weight"].clone()
            if mask.sum() == 0:
                mask[0] = True
            mask_sigma = sigma[mask].clamp(1e-6, 1 - 1e-6)
            bar_mu = (coord[mask] - data["target_uv"][mask]) / mask_sigma
            data.update({
                "mask_coord": coord[mask],
                "mask_sigma": mask_sigma,
                "nf_loss": torch.log(mask_sigma) - self.flow.log_prob(bar_mu).unsqueeze(-1),
            })

        self.select(data)
        return coord, data["pred_score"]

    @torch.no_grad()
    def select(self, data):
        r = self.local_resolution
        offset = (data["pred_coord"] * r).clamp(-r / 2, r / 2)
        s0 = data["scale0"][data["b_ids"]] if "scale0" in data else None
        s1 = data["scale1"][data["b_ids"]] if "scale1" in data else None

        def in_bounds(pts, hw, s):
            h, w = hw
            sw, sh = (s[:, 0], s[:, 1]) if s is not None else (1.0, 1.0)
            b = self.border_rm
            return ((pts[:, 0] >= b) & (pts[:, 0] <= w * sw - b)
                    & (pts[:, 1] >= b) & (pts[:, 1] <= h * sh - b))

        def valid(p0, p1):
            return ((data["mconf"] > self.mconf_thr)
                    & in_bounds(p0, data["hw0_i"], s0) & in_bounds(p1, data["hw1_i"], s1))

        # 0->1: refine the point in image 1
        off01 = offset.chunk(2)[0] if self.bi_directional_refine else offset
        mkpts0 = data["mkpts0_c"]
        mkpts1 = data["mkpts1_c"] + off01 * (s1 if s1 is not None else 1.0)
        mask = valid(mkpts0, mkpts1)

        if self.bi_directional_refine:
            # 1->0: refine the point in image 0
            off10 = offset.chunk(2)[1]
            mkpts0_ = data["mkpts0_c"] + off10 * (s0 if s0 is not None else 1.0)
            mkpts1_ = data["mkpts1_c"]
            mkpts0 = torch.cat([mkpts0, mkpts0_])
            mkpts1 = torch.cat([mkpts1, mkpts1_])
            mask = torch.cat([mask, valid(mkpts0_, mkpts1_)])
            data["mconf"] = torch.cat([data["mconf"], data["mconf"]])
            data["b_ids"] = torch.cat([data["b_ids"], data["b_ids"]])

            if self.sigma_selection:
                # keep the more confident direction of each pair
                score01, score10 = data["pred_score"].chunk(2)
                keep = torch.cat([score01 > score10, score01 <= score10])
                mask &= keep & (data["pred_score"] > self.sigma_thr)

        data.update({
            "m_bids": data["b_ids"][mask],
            "mkpts0_f": mkpts0[mask],
            "mkpts1_f": mkpts1[mask],
            "mconf": data["mconf"][mask],
        })
