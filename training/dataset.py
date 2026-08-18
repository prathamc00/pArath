from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REAL_TOKENS = {"real", "original", "authentic"}
FAKE_TOKENS = {"fake", "manipulated", "forged", "deepfake"}


@dataclass(frozen=True)
class Sample:
    image_path: Path
    label: int


def _label_from_path(path: Path) -> int | None:
    parts = [p.lower() for p in path.parts]
    if any(token in parts for token in REAL_TOKENS):
        return 0
    if any(token in parts for token in FAKE_TOKENS):
        return 1
    return None


class DeepfakeDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_file: str | Path | None = None,
        transform: Callable | None = None,
    ) -> None:
        self.data_root = Path(data_root).expanduser().resolve()
        self.split_file = Path(split_file).expanduser().resolve() if split_file else None
        self.transform = transform
        self.samples = self._build_samples()
        if not self.samples:
            raise ValueError(
                "No samples found. Ensure your dataset has image files inside folders "
                "whose names include either real/original or fake/manipulated."
            )

    def _build_samples(self) -> list[Sample]:
        if not self.data_root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.data_root}")

        selected: set[Path] | None = None
        if self.split_file:
            if not self.split_file.exists():
                raise FileNotFoundError(f"Split file not found: {self.split_file}")
            selected = set()
            for line in self.split_file.read_text(encoding="utf-8").splitlines():
                rel = line.strip()
                if not rel or rel.startswith("#"):
                    continue
                selected.add((self.data_root / rel).resolve())

        samples: list[Sample] = []
        for image_path in self.data_root.rglob("*"):
            if image_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            resolved_path = image_path.resolve()
            if selected is not None and resolved_path not in selected:
                continue

            label = _label_from_path(image_path)
            if label is None:
                continue
            samples.append(Sample(image_path=resolved_path, label=label))

        samples.sort(key=lambda x: str(x.image_path))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        image = Image.open(sample.image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, sample.label
