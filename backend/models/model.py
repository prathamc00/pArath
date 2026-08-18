from __future__ import annotations

import timm
import torch.nn as nn


def build_efficientnet_b4_binary(pretrained: bool = True) -> nn.Module:
    model = timm.create_model("efficientnet_b4", pretrained=pretrained)
    in_features = model.classifier.in_features
    model.classifier = nn.Linear(in_features, 1)
    return model
