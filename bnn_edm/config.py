"""Default config for BNN-EDM (plain dict, lower-case keys).

Matches the ReActNet stage-2 checkpoint (edm_binary_uav_visloc_stage2_reactnet.ckpt).
"""

import copy

_DEFAULT = {
    "local_resolution": 8,  # coarse matching at 1/8
    "backbone": {"block_dims": [32, 64, 128, 256, 256]},  # 1/2 -> 1/32
    "binary": {
        "enabled": True,
        "weight": True,  # 1-bit weights; False => stage 1 (binary activations only)
        "activation": True,  # 1-bit activations
        "backbone": True,  # binarize the 3x3 convs of the backbone
        "neck": True,  # binarize the 1x1 fc32/fc16/fc8 projections of the neck
    },
    "coarse": {
        "mconf_thr": 0.05,
        "border_rm": 0,
        "dsmax_temperature": 0.1,
        "topk": 2048,
        "ds_opt": True,
    },
    "fine": {
        "droprate": None,
        "coord_length": 16,
        "bi_directional_refine": True,
        "sigma_thr": 1e-6,
        "sigma_selection": True,
    },
}


def get_config(**overrides):
    """Return a fresh copy of the default config, shallow-merging per section."""
    cfg = copy.deepcopy(_DEFAULT)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(cfg.get(k), dict):
            cfg[k].update(v)
        else:
            cfg[k] = v
    return cfg
