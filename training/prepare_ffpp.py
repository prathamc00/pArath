from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from FF++ videos into real/fake folders.")
    parser.add_argument("--real-videos-root", type=str, required=True)
    parser.add_argument("--fake-videos-root", type=str, required=True)
    parser.add_argument("--output-root", type=str, required=True)
    parser.add_argument("--frames-per-video", type=int, default=12)
    parser.add_argument("--max-videos-per-class", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=380)
    return parser.parse_args()


def list_videos(root: Path) -> list[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    videos = [p for p in root.rglob("*") if p.suffix.lower() in exts]
    videos.sort()
    return videos


def extract_uniform_frames(
    video_path: Path, output_dir: Path, frames_per_video: int, image_size: int
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    positions = [int(i * (total_frames - 1) / max(frames_per_video - 1, 1)) for i in range(frames_per_video)]

    saved = 0
    for idx, pos in enumerate(positions):
        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out_path = output_dir / f"{video_path.stem}_f{idx:03d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved += 1

    cap.release()
    return saved


def process_class(
    class_name: str,
    videos_root: Path,
    output_root: Path,
    frames_per_video: int,
    max_videos_per_class: int,
    image_size: int,
) -> tuple[int, int]:
    videos = list_videos(videos_root)
    if max_videos_per_class > 0:
        videos = videos[:max_videos_per_class]

    class_dir = output_root / class_name
    total_saved = 0
    for i, video_path in enumerate(videos, start=1):
        saved = extract_uniform_frames(video_path, class_dir, frames_per_video, image_size)
        total_saved += saved
        if i % 100 == 0:
            print(f"[{class_name}] processed {i}/{len(videos)} videos, frames saved={total_saved}")
    return len(videos), total_saved


def main() -> None:
    args = parse_args()
    real_root = Path(args.real_videos_root).expanduser().resolve()
    fake_root = Path(args.fake_videos_root).expanduser().resolve()
    out_root = Path(args.output_root).expanduser().resolve()

    real_videos, real_frames = process_class(
        class_name="real",
        videos_root=real_root,
        output_root=out_root,
        frames_per_video=args.frames_per_video,
        max_videos_per_class=args.max_videos_per_class,
        image_size=args.image_size,
    )
    fake_videos, fake_frames = process_class(
        class_name="fake",
        videos_root=fake_root,
        output_root=out_root,
        frames_per_video=args.frames_per_video,
        max_videos_per_class=args.max_videos_per_class,
        image_size=args.image_size,
    )

    print("Done.")
    print(f"Real videos: {real_videos}, extracted frames: {real_frames}")
    print(f"Fake videos: {fake_videos}, extracted frames: {fake_frames}")
    print(f"Output dataset: {out_root}")


if __name__ == "__main__":
    main()
