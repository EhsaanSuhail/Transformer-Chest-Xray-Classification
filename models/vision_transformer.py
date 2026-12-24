"""Model 2 - Vision Transformer (ViT-S/16 from timm) with 1-channel input and 5 logits.

Shapes for a 224x224 input: 16x16 patch embedding [B,196,384] -> prepend [CLS]
+ learned position embedding [B,197,384] -> 12 encoder blocks (6 heads, MLP 1536)
-> LayerNorm -> [CLS] token [B,384] -> Linear 384->5.

Grayscale and pretrained-weight compatibility: with ``in_chans=1`` timm sums the
pretrained RGB patch-embedding kernels into one channel, which is equivalent to
feeding the grayscale image replicated over RGB. The default ViT-S/16 weights
(``augreg_in21k_ft_in1k``) were trained with mean=std=0.5 normalisation, identical
to the ``Normalize([0.5], [0.5])`` used by this project.
"""
from __future__ import annotations

import logging

import timm
from torch import nn

log = logging.getLogger("cxr")


def build_vit(arch: str = "vit_small_patch16_224", num_classes: int = 5, pretrained: bool = True,
              drop_rate: float = 0.0, drop_path_rate: float = 0.1, image_size: int = 224) -> nn.Module:
    model = timm.create_model(arch, pretrained=pretrained, num_classes=num_classes, in_chans=1,
                              img_size=image_size, drop_rate=drop_rate, drop_path_rate=drop_path_rate)
    mean, std = model.pretrained_cfg.get("mean"), model.pretrained_cfg.get("std")
    if pretrained and (mean is None or std is None or set(mean) != {0.5} or set(std) != {0.5}):
        log.warning("%s pretrained weights expect mean=%s std=%s, but inputs use Normalize([0.5],[0.5]); "
                    "fine-tuning will adapt, but the pretrained input statistics differ", arch, mean, std)
    return model
