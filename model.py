"""Dense segmentation adaptation of the official GE-ViT (Xu et al., UAI 2023).

Uses p4m (D4) discretization of E(2). Pooling limits translation equivariance
to the sampling lattice; arbitrary-angle rotations are not exact symmetries.
"""
import sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent / 'vendor' / 'GEVit'))
from g_selfatt.groups import E2
from g_selfatt.nn import LiftLocalSelfAttention, GroupLocalSelfAttention, TransformerBlock


class GEViTFPN(nn.Module):
    def __init__(self, channels=(24, 48, 72), heads=2, patch_size=3):
        super().__init__()
        self.group = E2(8)
        self.lift = LiftLocalSelfAttention(self.group, 3, 12, channels[0], heads, patch_size, 0.)
        self.norm = nn.GroupNorm(1, channels[0])
        self.stages = nn.ModuleList()
        previous = channels[0]
        for width in channels:
            attention = GroupLocalSelfAttention(self.group, previous, 12, width, heads, patch_size, 0.)
            self.stages.append(TransformerBlock(previous, width, attention, 'LayerNorm', 'Swish', 0, 0., 3))
            previous = width
        self.laterals = nn.ModuleList(nn.Conv3d(c, 32, 1) for c in channels)
        # Pointwise group-space decoder preserves the spatial/group actions.
        self.fuse = nn.Sequential(nn.Conv3d(32, 32, 1), nn.GroupNorm(1, 32), nn.SiLU(), nn.Conv3d(32, 3, 1))

    def forward(self, x):
        size = x.shape[-2:]
        # At 256x256: lift at 128, group attention at 64, 32, 16.
        x = F.avg_pool2d(x, 2)
        self.lift.inf_outside = None
        x = F.silu(self.norm(self.lift(x)))
        features = []
        for block in self.stages:
            x = F.avg_pool3d(x, (1, 2, 2))
            # Upstream caches a spatial padding mask; invalidate on size changes.
            block.attention[2].inf_outside = None
            x = block(x)
            features.append(x)
        pyramid = None
        for feature, lateral in zip(reversed(features), reversed(self.laterals)):
            y = lateral(feature)
            if pyramid is not None:
                b, c, g, h, w = pyramid.shape
                pyramid = F.interpolate(pyramid.reshape(b, c*g, h, w), size=y.shape[-2:], mode='bilinear', align_corners=False).reshape_as(y)
                y = y + pyramid
            pyramid = y
        logits = self.fuse(pyramid).mean(2)
        return F.interpolate(logits, size=size, mode='bilinear', align_corners=False)


def loss_fn(logits, target):
    """Soft foreground Jaccard plus class-weighted CE to teach boundaries."""
    probs = logits.softmax(1)
    fg = probs[:, 1:].sum(1)
    truth = (target > 0).float()
    intersection = (fg * truth).sum((-2, -1))
    union = (fg + truth - fg * truth).sum((-2, -1))
    jaccard = 1 - ((intersection + 1e-6) / (union + 1e-6)).mean()
    ce = F.cross_entropy(logits, target, weight=logits.new_tensor([1., 1., 3.]))
    return jaccard + ce, jaccard
