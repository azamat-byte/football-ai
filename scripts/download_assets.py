"""Download official pretrained YOLO weights and sample broadcast clips from roboflow/sports."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import gdown

ROOT = Path(__file__).resolve().parents[1]

WEIGHT_ASSETS = {
    "football-player-detection.pt": "17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q",
    "football-pitch-detection.pt": "1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf",
    "football-ball-detection.pt": "1isw4wx-MK9h9LMr36VvIWlJD6ppUvw7V",
}

SAMPLE_VIDEOS = {
    "0bfacc_0.mp4": "12TqauVZ9tLAv8kWxTTBFWtgt2hNQ4_ZF",
    "2e57b9_0.mp4": "19PGw55V8aA6GZu5-Aac5_9mCy3fNxmEf",
    "08fd33_0.mp4": "1OG8K6wqUw9t7lp9ms1M48DxRhwTYciK-",
    "573e61_0.mp4": "1yYPKuXbHsCxqjA9G-S6aeR2Kcnos8RPU",
    "121364_0.mp4": "1vVwjW1dE1drIdd4ZSILfbCGPD4weoNiu",
}


def download_file(file_id: str, dest: Path, force: bool = False) -> None:
    if dest.exists() and not force:
        print(f"[skip] {dest.name} already exists")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    print(f"[download] {dest.name} -> {dest}")
    gdown.download(url, str(dest), quiet=False)


def build_60s_test_video(clip_a: Path, clip_b: Path, out_path: Path) -> Path:
    """Concatenate two 30s 1080p broadcast clips into a 60s (1500-frame) test video."""
    cap_a = cv2.VideoCapture(str(clip_a))
    cap_b = cv2.VideoCapture(str(clip_b))
    if not cap_a.isOpened() or not cap_b.isOpened():
        cap_a.release()
        cap_b.release()
        raise RuntimeError("Could not open source clips to build 60s test video.")

    fps = float(cap_a.get(cv2.CAP_PROP_FPS) or 25.0)
    w = int(cap_a.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap_a.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    total = 0
    try:
        for cap in (cap_a, cap_b):
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                writer.write(frame)
                total += 1
    finally:
        writer.release()
        cap_a.release()
        cap_b.release()

    print(f"[built] {out_path} ({total} frames, {total / fps:.1f}s @ {fps:.1f} FPS, {w}x{h})")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download roboflow/sports weights and sample broadcast clips.")
    parser.add_argument("--weights", action="store_true", help="Download pretrained YOLO .pt weights into weights/")
    parser.add_argument("--videos", action="store_true", help="Download sample broadcast MP4 clips into data/")
    parser.add_argument("--clip", type=str, default=None, help="Download a single sample clip by filename (e.g. 0bfacc_0.mp4)")
    parser.add_argument("--make-60s", action="store_true", help="Download two 30s clips (0bfacc + 2e57b9) and stitch into data/test_match_60s.mp4")
    parser.add_argument("--make-60s-v2", action="store_true", help="Download two unseen 30s clips (08fd33 + 573e61) and stitch into data/test_match_60s_v2.mp4")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    if not args.weights and not args.videos and not args.clip and not args.make_60s and not args.make_60s_v2:
        args.weights = True
        args.clip = "0bfacc_0.mp4"

    if args.weights:
        for fname, fid in WEIGHT_ASSETS.items():
            download_file(fid, ROOT / "weights" / fname, force=args.force)

    if args.videos:
        for fname, fid in SAMPLE_VIDEOS.items():
            download_file(fid, ROOT / "data" / fname, force=args.force)
    elif args.clip:
        if args.clip not in SAMPLE_VIDEOS:
            raise ValueError(f"Unknown clip '{args.clip}'. Choose from: {list(SAMPLE_VIDEOS)}")
        download_file(SAMPLE_VIDEOS[args.clip], ROOT / "data" / args.clip, force=args.force)

    if args.make_60s:
        clip_a = ROOT / "data" / "0bfacc_0.mp4"
        clip_b = ROOT / "data" / "2e57b9_0.mp4"
        download_file(SAMPLE_VIDEOS["0bfacc_0.mp4"], clip_a, force=args.force)
        download_file(SAMPLE_VIDEOS["2e57b9_0.mp4"], clip_b, force=args.force)
        out_60s = ROOT / "data" / "test_match_60s.mp4"
        if not out_60s.exists() or args.force:
            build_60s_test_video(clip_a, clip_b, out_60s)
        else:
            print(f"[skip] {out_60s.name} already exists")

    if args.make_60s_v2:
        clip_a = ROOT / "data" / "08fd33_0.mp4"
        clip_b = ROOT / "data" / "573e61_0.mp4"
        download_file(SAMPLE_VIDEOS["08fd33_0.mp4"], clip_a, force=args.force)
        download_file(SAMPLE_VIDEOS["573e61_0.mp4"], clip_b, force=args.force)
        out_60s_v2 = ROOT / "data" / "test_match_60s_v2.mp4"
        if not out_60s_v2.exists() or args.force:
            build_60s_test_video(clip_a, clip_b, out_60s_v2)
        else:
            print(f"[skip] {out_60s_v2.name} already exists")


if __name__ == "__main__":
    main()
