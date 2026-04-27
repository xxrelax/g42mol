import torch.nn as nn
from hydra.utils import instantiate as h_instantiate


def hydra_build(cfg, default=None):
    if cfg is None or (isinstance(cfg, dict) and "_target_" not in cfg):
        return default or nn.Identity()
    if isinstance(cfg, nn.Module):
        return cfg
    return h_instantiate(cfg)