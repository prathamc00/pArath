from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torch.utils.data import random_split
from tqdm import tqdm

from augmentations import build_train_transforms, build_val_transforms
from dataset import DeepfakeDataset
from backend.models.model import build_efficientnet_b4_binary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientNet-B4 on FaceForensics++ frames")
    parser.add_argument("--config", type=str, default="training/config.yaml")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--train-split", type=str, default=None)
    parser.add_argument("--val-split", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    return parser.parse_args()


def load_config(config_path: str, args: argparse.Namespace) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    overrides = {
        "data_root": args.data_root,
        "train_split": args.train_split,
        "val_split": args.val_split,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "image_size": args.image_size,
        "num_workers": args.num_workers,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
    }
    for key, value in overrides.items():
        if value is not None:
            cfg[key] = value
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg: dict):
    train_split = cfg.get("train_split")
    val_split = cfg.get("val_split")

    if val_split:
        if not train_split:
            raise ValueError("When val_split is provided, train_split must also be provided.")
        train_ds = DeepfakeDataset(
            data_root=cfg["data_root"],
            split_file=train_split,
            transform=build_train_transforms(cfg["image_size"]),
        )
        val_ds = DeepfakeDataset(
            data_root=cfg["data_root"],
            split_file=val_split,
            transform=build_val_transforms(cfg["image_size"]),
        )
    else:
        full_train = DeepfakeDataset(
            data_root=cfg["data_root"],
            split_file=train_split,
            transform=build_train_transforms(cfg["image_size"]),
        )
        full_val = DeepfakeDataset(
            data_root=cfg["data_root"],
            split_file=train_split,
            transform=build_val_transforms(cfg["image_size"]),
        )
        if len(full_train) < 2:
            raise ValueError("Need at least 2 images to build automatic train/val split.")
        val_len = max(int(len(full_train) * cfg["val_ratio"]), 1)
        train_len = len(full_train) - val_len
        if train_len <= 0:
            train_len = len(full_train) - 1
            val_len = 1
        generator = torch.Generator().manual_seed(cfg["seed"])
        train_ds, _ = random_split(full_train, [train_len, val_len], generator=generator)
        _, val_ds = random_split(full_val, [train_len, val_len], generator=generator)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["batch_size"],
        shuffle=True,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["batch_size"],
        shuffle=False,
        num_workers=cfg["num_workers"],
        pin_memory=True,
    )
    return train_loader, val_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    context = torch.enable_grad if is_train else torch.no_grad
    with context():
        for images, labels in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True).unsqueeze(1)

            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.numel()
            total_loss += loss.item() * images.size(0)

    avg_loss = total_loss / max(len(loader.dataset), 1)
    acc = correct / max(total, 1)
    return avg_loss, acc


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, args)
    set_seed(cfg["seed"])

    output_dir = Path(cfg["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, val_loader = build_dataloaders(cfg)

    model = build_efficientnet_b4_binary(pretrained=True).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"])

    best_val_acc = -1.0
    history = []

    for epoch in range(1, cfg["epochs"] + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        history.append(metrics)
        print(
            f"Epoch {epoch}/{cfg['epochs']} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir / "best_model.pt"
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": cfg,
                    "epoch": epoch,
                    "val_acc": val_acc,
                },
                ckpt_path,
            )
            print(f"Saved best checkpoint to {ckpt_path}")

    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best val_acc={best_val_acc:.4f}")


if __name__ == "__main__":
    main()
