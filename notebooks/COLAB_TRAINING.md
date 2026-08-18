# FaceForensics++ Training on Colab

## 1) Runtime setup

Upload `pArath.zip` to your Colab workspace using the Files sidebar (or the cell below), then run this:

```python
# Cell 1 - Extract and Install
import zipfile
import os

print("Extracting pArath.zip...")
with zipfile.ZipFile("pArath.zip", "r") as z:
    z.extractall("/content/pArath")

%cd /content/pArath
!pip install -r requirements.txt -q
print("Ready!")
```

## 2) Mount Drive (recommended for checkpoints/dataset)

```bash
from google.colab import drive
drive.mount("/content/drive")
```

## 3) Prepare dataset format

Your training loader expects image frames under:

```text
/content/ffpp_frames/
  real/
  fake/
```

If you currently have FF++ videos, convert them with:

```bash
!python training/prepare_ffpp.py \
  --real-videos-root "/content/drive/MyDrive/ffpp/original_sequences" \
  --fake-videos-root "/content/drive/MyDrive/ffpp/manipulated_sequences" \
  --output-root "/content/ffpp_frames" \
  --frames-per-video 12 \
  --image-size 380
```

## 4) Create split files (optional but recommended)

```bash
!python training/make_splits.py \
  --data-root "/content/ffpp_frames" \
  --output-dir "/content/ffpp_splits" \
  --val-ratio 0.2 \
  --seed 42
```

## 5) Train

```bash
!python training/train.py \
  --config training/config.yaml \
  --data-root "/content/ffpp_frames" \
  --train-split "/content/ffpp_splits/train.txt" \
  --val-split "/content/ffpp_splits/val.txt" \
  --output-dir "/content/drive/MyDrive/ffpp_runs/baseline_efficientnet_b4"
```

If you do not provide split files, training auto-creates a train/val split using `val_ratio`.

## 6) Use checkpoint for inference

Best checkpoint path after training:

```text
/content/drive/MyDrive/ffpp_runs/baseline_efficientnet_b4/best_model.pt
```
