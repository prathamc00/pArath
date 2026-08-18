from __future__ import annotations

from pathlib import Path

import torch

from backend.models.model import build_efficientnet_b4_binary


def load_model(model_path: str, device: torch.device | None = None):
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_efficientnet_b4_binary(pretrained=False)
    checkpoint = torch.load(Path(model_path), map_location=target_device)


    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    else:
        model.load_state_dict(checkpoint)

    model.to(target_device)
    model.eval()
    return model
