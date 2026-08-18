from __future__ import annotations

import argparse
import random
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create train/val split txt files from a frame dataset.")
    parser.add_argument("--data-root", type=str, required=True, help="Folder containing real/ and fake/")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def gather_images(data_root: Path) -> list[Path]:
    paths = [p for p in data_root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES]
    paths.sort()
    return paths


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    images = gather_images(data_root)
    if len(images) < 2:
        raise ValueError("Need at least 2 images to generate train/val splits.")

    rng = random.Random(args.seed)
    rng.shuffle(images)

    val_count = max(1, int(len(images) * args.val_ratio))
    train_count = len(images) - val_count
    if train_count <= 0:
        train_count = len(images) - 1
        val_count = 1

    train_paths = images[:train_count]
    val_paths = images[train_count:]

    train_txt = "\n".join(str(p.relative_to(data_root)).replace("\\", "/") for p in train_paths)
    val_txt = "\n".join(str(p.relative_to(data_root)).replace("\\", "/") for p in val_paths)

    (out_dir / "train.txt").write_text(train_txt, encoding="utf-8")
    (out_dir / "val.txt").write_text(val_txt, encoding="utf-8")

    print(f"Train images: {len(train_paths)}")
    print(f"Val images: {len(val_paths)}")
    print(f"Split files saved in {out_dir}")


if __name__ == "__main__":
    main()
