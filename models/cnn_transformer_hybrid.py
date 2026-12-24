"""Model 3 - integrated CNN-Transformer hybrid (one network, trained end to end).

Grayscale image [B,1,224,224]
  -> DenseNet-121 stem + dense blocks 1-3 (same pretrained weights as Model 1) [B,1024,14,14]
  -> BN + ReLU (pretrained transition-3 BN) -> 1x1 conv token projection [B,384,14,14]
  -> flatten to 196 tokens + fixed 2-D sine-cosine position embedding [B,196,384]
  -> 4 pre-norm Transformer encoder layers (6 heads, MLP 1536) [B,196,384]
  -> LayerNorm -> mean over tokens [B,384] -> Linear 384->5.

The Transformer attends over the CNN's spatial feature map, so local texture
features from the CNN are related across the whole image by self-attention.
"""
from __future__ import annotations

import torch
from torch import nn

from models.cnn_baseline import densenet121_grayscale


def sincos_2d_position_embedding(height: int, width: int, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """Fixed 2-D sine-cosine position embedding of shape [1, height*width, dim]."""
    if dim % 4 != 0:
        raise ValueError(f"embedding dim must be divisible by 4, got {dim}")
    ys, xs = torch.meshgrid(torch.arange(height, dtype=torch.float32),
                            torch.arange(width, dtype=torch.float32), indexing="ij")
    omega = 1.0 / temperature ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4))
    x = xs.flatten()[:, None] * omega[None, :]
    y = ys.flatten()[:, None] * omega[None, :]
    return torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], dim=1)[None]


class CNNTransformerHybrid(nn.Module):
    def __init__(self, num_classes: int = 5, pretrained: bool = True, embed_dim: int = 384, depth: int = 4,
                 num_heads: int = 6, mlp_ratio: float = 4.0, dropout: float = 0.1, drop_rate: float = 0.0,
                 memory_efficient: bool = False, image_size: int = 224):
        super().__init__()
        f = densenet121_grayscale(pretrained, memory_efficient).features
        # DenseNet-121 up to (and including) dense block 3: stride 16, 1024 channels.
        self.backbone = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0, f.denseblock1, f.transition1,
                                      f.denseblock2, f.transition2, f.denseblock3)
        backbone_channels = f.transition3.norm.num_features
        # Reuse the pretrained BN that normalises dense block 3's output inside transition 3.
        self.feature_norm = nn.Sequential(f.transition3.norm, nn.ReLU(inplace=True))
        self.token_proj = nn.Conv2d(backbone_channels, embed_dim, kernel_size=1)

        self.grid = (image_size // 16, image_size // 16)
        self.register_buffer("pos_embed", sincos_2d_position_embedding(*self.grid, embed_dim), persistent=False)
        self.pos_drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads,
                                           dim_feedforward=int(embed_dim * mlp_ratio), dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.head_drop = nn.Dropout(drop_rate)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.zeros_(self.head.bias)

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Encoded tokens [B, N, embed_dim] (N = 196 for a 224x224 input)."""
        fmap = self.token_proj(self.feature_norm(self.backbone(x)))
        _, dim, h, w = fmap.shape
        tokens = fmap.flatten(2).transpose(1, 2)
        if (h, w) == self.grid:
            pos = self.pos_embed
        else:
            pos = sincos_2d_position_embedding(h, w, dim).to(tokens.device)
        tokens = self.pos_drop(tokens + pos.to(tokens.dtype))
        return self.norm(self.encoder(tokens))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self.forward_tokens(x).mean(dim=1)
        return self.head(self.head_drop(pooled))
