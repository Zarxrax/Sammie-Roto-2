"""
Helper functions for loading MatAnyone models from local checkpoints.
Supports MatAnyone, MatAnyone 2 and MatAnyone-E: the architecture (decoder type / widths) and
Sparse Memory Propagation setting are detected from the checkpoint itself.
"""

import torch

from matanyone.config import config_for_weights
from matanyone.model.matanyone import MatAnyone


def get_matanyone_model(ckpt_path, device=None) -> MatAnyone:
    # Read the weights first so the config can be matched to the checkpoint
    model_weights = torch.load(
        ckpt_path,
        map_location=device if device is not None else "cpu",
        weights_only=True,
    )

    cfg = config_for_weights(model_weights)
    cfg.model.pretrained_resnet = False   # skip ImageNet ResNet downloads

    matanyone = MatAnyone(cfg, single_object=True)
    matanyone = (matanyone.to(device) if device is not None else matanyone.cuda()).eval()

    matanyone.load_weights(model_weights)

    return matanyone
