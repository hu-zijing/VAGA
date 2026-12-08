"""VAGA-ABD multiview action-boundary detector."""

from types import SimpleNamespace as NS
import torch
from torch import nn
from ._vendor.efficientgebd import baseline


class BoundaryModel(nn.Module):
    # K=8 local window + two temporal classifier convolutions.
    halo = 10

    def __init__(self, pretrained=None, multiview=False):
        super().__init__()
        cfg = NS(
            MODEL=NS(
                BACKBONE=NS(NAME="resnet50"),
                FPN_START_IDX=0,
                CAT_PREV=True,
                HEAD_CHOICE=[1],
                LOSS_WEIGHT=[1],
                DIMENSION=512,
                K=8,
                NUM_TSLICE=1,
                NUM_BLOCKS=3,
                RESNET_TYPE=1,
                IS_BASIC=False,
            ),
            DATASETS=NS(TRAIN=["GEBD_train"]),
            INPUT=NS(SEQUENCE_LENGTH=100),
        )
        self.net = baseline.BaseModel(cfg)
        self.multiview = multiview
        if multiview:
            self.fusion = nn.Sequential(nn.Conv1d(3 * 512, 512, 1), nn.ReLU())
        if pretrained:
            state = torch.load(pretrained, map_location="cpu", weights_only=True)
            state = {
                k: v
                for k, v in state.items()
                if not k.startswith("fc.") and not k.endswith("num_batches_tracked")
            }
            self.net.backbone.load_state_dict(state, strict=True)

    def forward(self, frames, targets=None, mask=None, view_present=None):
        time_dim = 2 if self.multiview else 1
        for head in self.net.diff_head:
            head.nw = frames.shape[time_dim]
        inputs = {"imgs": frames}
        if mask is not None:
            inputs["frame_masks"] = mask
        if self.multiview:
            if frames.ndim != 6 or frames.shape[1] != 3:
                raise ValueError("Expected [batch, 3 views, time, RGB, height, width]")
            b, v, t, c, h, w = frames.shape
            flat = frames.reshape(b * v, t, c, h, w)
            if view_present is None:
                features = self.net.forward_features({"imgs": flat})[0]
            else:
                present = torch.as_tensor(
                    view_present, device=frames.device, dtype=torch.bool
                )
                if present.shape != (b, v) or not present[:, 0].all():
                    raise ValueError("Each sample needs a main view")
                indices = present.flatten().nonzero(as_tuple=True)[0]
                encoded = self.net.forward_features({"imgs": flat[indices]})[0]
                # Missing cameras never enter the encoder; their features are exactly zero.
                features = encoded.new_zeros((b * v, 512, t)).index_copy(
                    0, indices, encoded
                )
            fused = self.fusion(features.reshape(b, v * 512, t))
            out = self.net.classify_features([fused], inputs, targets)
        else:
            out = self.net(inputs, targets)
        return sum(out) if self.training else out[:, 0]
