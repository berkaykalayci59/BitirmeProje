"""Mendeley Koyun/Keci Yuz Videolarindan En Net Cok-Acili Kareleri Cikarici.

Her hayvanin yuz videosunu K esit zaman dilimine (bin) boler; her dilimde
Laplacian varyansi en yuksek (en net, bulanik olmayan) kareyi secip JPEG
olarak kaydeder. Boylece 4 sabit foto + 6 video karesi = ~10 aci elde edilir.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


def extract_sharpest_bins(video_path: Path, out_dir: Path, prefix: str, num_bins: int = 6) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0

    saved = 0
    step = max(1, total // num_bins)
    for b in range(num_bins):
        start = b * step
        end = total if b == num_bins - 1 else min(total, (b + 1) * step)
        if start >= end:
            continue
        # Her bin icinde esit aralikli 4 aday kareden en net olani sec
        cand_indices = sorted(
            {min(end - 1, start + (i * max(1, (end - start) // 4))) for i in range(4)}
        )
        best_score = -1.0
        best_frame = None
        for idx in cand_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if score > best_score:
                best_score = score
                best_frame = frame

        if best_frame is not None:
            out_path = out_dir / f"{prefix}_V_{b:02d}.jpg"
            cv2.imwrite(str(out_path), best_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            saved += 1

    cap.release()
    return saved


def process_root(root: Path, num_bins: int, delete_videos: bool) -> tuple[int, int]:
    if not root.exists():
        return 0, 0
    animals = 0
    frames_saved = 0
    for animal_dir in sorted(root.iterdir()):
        if not animal_dir.is_dir():
            continue
        vid_dir = animal_dir / "video"
        img_dir = animal_dir / "image"
        img_dir.mkdir(parents=True, exist_ok=True)
        if not vid_dir.exists():
            continue
        for vp in sorted(vid_dir.glob("*.mp4")):
            frames_saved += extract_sharpest_bins(vp, img_dir, animal_dir.name, num_bins)
        animals += 1
        if delete_videos:
            shutil.rmtree(vid_dir)
    return animals, frames_saved


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--delete-videos", action="store_true")
    args = parser.parse_args()

    for name in ("mendeley_sheep_id", "mendeley_goat_id"):
        root = Path("ai-pipeline/data/raw") / name
        animals, frames = process_root(root, args.bins, args.delete_videos)
        print(f"{name}: {animals} hayvan, {frames} net video karesi cikarildi.")


if __name__ == "__main__":
    main()
