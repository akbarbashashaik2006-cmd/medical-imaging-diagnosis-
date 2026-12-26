"""Vision models: metadata-aware CXR classifier (+Grad-CAM hooks) and Faster R-CNN lesion detector."""
from __future__ import annotations

import timm
import torch
import torch.nn as nn

from src import config as C


class CXRClassifier(nn.Module):
    """CNN backbone + patient-metadata fusion -> 3 classes (Normal / Lung Opacity / Other)."""

    def __init__(self, backbone: str = C.CLS_BACKBONE, num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="",
                                          drop_path_rate=0.1)
        nf = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.norm = nn.LayerNorm(nf)
        self.meta = nn.Sequential(nn.Linear(C.META_DIM, 32), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(0.3)
        self.head = nn.Linear(nf + 32, num_classes)

    def features(self, x):
        return self.backbone.forward_features(x)           # B x C x h x w (Grad-CAM target)

    def embed(self, fmap):
        return torch.flatten(self.pool(fmap), 1)             # B x C (case-similarity embedding)

    def classify(self, fmap, meta):
        z = torch.cat([self.norm(self.embed(fmap)), self.meta(meta)], dim=1)
        return self.head(self.drop(z))

    def forward(self, x, meta):
        return self.classify(self.features(x), meta)


def build_detector(pretrained: bool = True):
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(weights=weights, min_size=C.DET_IMG_SIZE, max_size=C.DET_IMG_SIZE,
                                       box_detections_per_img=8)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, 2)
    return model
