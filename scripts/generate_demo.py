"""Generate a complete offline synthetic tactical demo (MP4 + Parquet + freeze-frame PNGs)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pitch_control_cv.config import PipelineConfig
from pitch_control_cv.pipeline import FootballCVPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate offline synthetic tactical demo outputs.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "demo_synthetic")
    parser.add_argument("--duration-s", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=25.0)
    args = parser.parse_args()

    cfg = PipelineConfig()
    cfg.detector.backend = "synthetic"
    cfg.team_classifier.team_0_attacks_right = True
    cfg.render.save_video = True
    cfg.render.save_freeze_frames = True

    pipeline = FootballCVPipeline(cfg)
    summary = pipeline.run_synthetic(
        output_dir=args.output_dir,
        duration_s=args.duration_s,
        fps=args.fps,
    )
    print(f"\nDemo ready in: {summary.output_dir}")
    print(f"  Video        : {summary.video_path}")
    print(f"  Pass events  : {len(summary.pass_events)}")
    print(f"  Freeze-frames: {len(summary.freeze_frame_paths)}")


if __name__ == "__main__":
    main()
