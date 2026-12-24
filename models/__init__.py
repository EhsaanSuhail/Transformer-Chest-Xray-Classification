"""Model factory: ``build_model(cfg["model"])`` returns a network mapping [B,1,H,W] to [B,5] logits."""
from __future__ import annotations

from torch import nn

MODEL_NAMES = ("cnn", "vit", "hybrid")


def build_model(cfg_model: dict, num_classes: int = 5, image_size: int = 224) -> nn.Module:
    name = cfg_model["name"]
    pretrained = bool(cfg_model.get("pretrained", True))
    drop_rate = float(cfg_model.get("drop_rate", 0.0))
    if name == "cnn":
        from models.cnn_baseline import DenseNet121Classifier
        c = cfg_model.get("cnn", {})
        return DenseNet121Classifier(num_classes, pretrained, drop_rate, bool(c.get("memory_efficient", False)))
    if name == "vit":
        from models.vision_transformer import build_vit
        c = cfg_model.get("vit", {})
        return build_vit(c.get("arch", "vit_small_patch16_224"), num_classes, pretrained, drop_rate,
                         float(c.get("drop_path_rate", 0.1)), image_size)
    if name == "hybrid":
        from models.cnn_transformer_hybrid import CNNTransformerHybrid
        c = cfg_model.get("hybrid", {})
        return CNNTransformerHybrid(num_classes, pretrained, int(c.get("embed_dim", 384)), int(c.get("depth", 4)),
                                    int(c.get("num_heads", 6)), float(c.get("mlp_ratio", 4.0)),
                                    float(c.get("dropout", 0.1)), drop_rate,
                                    bool(c.get("memory_efficient", False)), image_size)
    raise ValueError(f"unknown model {name!r}; choose one of {MODEL_NAMES}")


def new_layer_parameters(model: nn.Module) -> list[nn.Parameter]:
    """Parameters of the layers that start from random initialisation instead of pretrained weights.

    cnn: the Linear ``classifier``. vit: the Linear ``head``. hybrid: the 1x1 ``token_proj``, the Transformer
    ``encoder``, the final ``norm`` and the ``head`` (its DenseNet trunk, including ``feature_norm``, is
    pretrained). Used by ``optim.new_layers_lr`` to give these layers their own learning rate.
    """
    from timm.models.vision_transformer import VisionTransformer

    from models.cnn_baseline import DenseNet121Classifier
    from models.cnn_transformer_hybrid import CNNTransformerHybrid
    if isinstance(model, CNNTransformerHybrid):
        modules = [model.token_proj, model.encoder, model.norm, model.head]
    elif isinstance(model, DenseNet121Classifier):
        modules = [model.classifier]
    elif isinstance(model, VisionTransformer):
        modules = [model.head]
    else:
        raise TypeError(f"no new-layer definition for {type(model).__name__}")
    return [param for module in modules for param in module.parameters()]


# Layer-wise learning-rate decay (``optim.layer_decay``), DenseNet-121 only. Stages are ordered from the top
# (stage 0, learning rate = optim.lr) to the bottom (stage 3, optim.lr * decay**3); module names are the ones of
# models/cnn_baseline.py (``features`` = torchvision DenseNet-121 features, then ``classifier``). Each transition
# belongs to the dense block whose output it compresses; the 1-channel stem belongs to the earliest stage.
LLRD_STAGES_DENSENET = (
    ("stage0", ("features.denseblock4.", "features.norm5.", "classifier.")),
    ("stage1", ("features.denseblock3.", "features.transition3.")),
    ("stage2", ("features.denseblock2.", "features.transition2.")),
    ("stage3", ("features.conv0.", "features.norm0.", "features.denseblock1.", "features.transition1.")),
)


def llrd_stages(model: nn.Module) -> list[tuple[str, list[tuple[str, nn.Parameter]]]]:
    """``[(stage name, [(parameter name, parameter), ...]), ...]`` from top to bottom, for ``optim.layer_decay``.

    Every parameter of the model (trainable or not) must fall into exactly one stage; anything else raises at once,
    so no parameter can be dropped or duplicated silently. Only ``DenseNet121Classifier`` is supported.
    """
    from models.cnn_baseline import DenseNet121Classifier
    if not isinstance(model, DenseNet121Classifier):
        raise TypeError(f"optim.layer_decay is only defined for the DenseNet-121 model (cnn), not {type(model).__name__}")
    stages = [(name, []) for name, _ in LLRD_STAGES_DENSENET]
    for pname, param in model.named_parameters():
        hits = [i for i, (_, prefixes) in enumerate(LLRD_STAGES_DENSENET) if pname.startswith(prefixes)]
        if len(hits) != 1:
            raise ValueError(f"layer-wise LR decay: parameter {pname!r} matches {len(hits)} stages (must match exactly one)")
        stages[hits[0]][1].append((pname, param))
    return stages


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
