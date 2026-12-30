"""Main CLI entrypoint for running the Football CV Pitch Control & Passing-Lane pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly without editable install
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pitch_control_cv.config import PipelineConfig
from pitch_control_cv.pipeline import FootballCVPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Football CV: Pure-Physics Pitch Control & Passing-Lane Analyzer"
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--video", type=Path, help="Path to input broadcast football video (.mp4)")
    src_group.add_argument("--synthetic", action="store_true", help="Run built-in 11v11 synthetic tactical scenario")

    parser.add_argument("--output-dir", type=Path, default=Path("outputs/run_01"), help="Directory for MP4, Parquet & PNG outputs")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on number of video frames to process")
    parser.add_argument("--duration-s", type=float, default=10.0, help="Duration in seconds for --synthetic mode")
    parser.add_argument("--fps", type=float, default=25.0, help="FPS for --synthetic mode")

    # Model backend options
    parser.add_argument("--player-weights", type=Path, default=None, help="Local YOLO player detection .pt weights")
    parser.add_argument("--pitch-weights", type=Path, default=None, help="Local YOLO 32-keypoint pitch .pt weights")
    parser.add_argument("--ball-weights", type=Path, default=None, help="Optional dedicated local YOLO ball .pt weights")
    parser.add_argument("--device", type=str, default="cpu", help="Inference device for local YOLO ('cpu' or 'cuda')")
    parser.add_argument("--imgsz", type=int, default=1280, help="Inference resolution for local player YOLO model")
    parser.add_argument("--half", action="store_true", help="Enable FP16 half-precision inference on CUDA GPU (~1.7x faster)")
    parser.add_argument("--pitch-first", action="store_true", help="Run pitch keypoints first and skip player/ball detection on close-ups/replays")
    parser.add_argument("--no-cache", action="store_true", help="Disable local disk caching for Roboflow API calls")

    # Full 90-minute streaming & checkpointing options
    parser.add_argument(
        "--full-match",
        action="store_true",
        help="Preset for 90-min matches: --streaming, --sample-fps 5, --half, --pitch-first, compact 640p annotated.mp4 + highlights.mp4, checkpoints every 2500 frames",
    )
    parser.add_argument("--streaming", action="store_true", help="Use constant-RAM single-pass streaming mode with Parquet checkpointing")
    parser.add_argument("--sample-fps", type=float, default=None, help="Target analysis FPS in streaming mode (e.g. 5.0 or 2.5)")
    parser.add_argument("--checkpoint-every", type=int, default=2500, help="Flush Parquet checkpoint every N analyzed frames (streaming mode)")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted streaming run from checkpoint_state.json")

    # Team classifier & physics overrides
    parser.add_argument("--team-classifier", choices=["color", "siglip"], default="color")
    parser.add_argument("--pitch-preset", choices=["fifa", "roboflow_compat"], default="fifa")
    parser.add_argument("--team0-attacks", choices=["auto", "right", "left"], default="auto")
    parser.add_argument("--no-video", action="store_true", help="Skip annotated.mp4 rendering (export Parquet, report & PNGs only)")
    parser.add_argument("--save-highlights", action="store_true", help="Auto-generate highlights.mp4 tactical reel around detected pass events")
    parser.add_argument("--no-highlights", action="store_true", help="Disable automatic highlights.mp4 generation in --full-match mode")
    parser.add_argument("--video-height", type=int, default=None, help="Max composite video height in pixels (default 640 in --full-match mode)")
    parser.add_argument("--no-h264", action="store_true", help="Skip automatic ffmpeg H.264 re-encoding")
    parser.add_argument("--max-freeze-frames", type=int, default=40, help="Cap standard freeze-frame PNGs (line-breaking passes always saved)")
    parser.add_argument("--show-pitch-grid", action="store_true", help="Overlay inverse-projected pitch wireframe on broadcast")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PipelineConfig()

    # Apply --full-match preset defaults cleanly without clobbering explicit user flags
    use_streaming = args.streaming or args.full_match
    sample_fps = args.sample_fps if args.sample_fps is not None else (5.0 if args.full_match else None)
    use_half = args.half or args.full_match
    use_pitch_first = args.pitch_first or args.full_match
    save_video = not args.no_video
    save_highlights = (args.save_highlights or args.full_match) and (not args.no_highlights)
    video_height = args.video_height if args.video_height is not None else (640 if args.full_match else None)

    if args.player_weights and args.pitch_weights:
        cfg.detector.backend = "ultralytics"
        cfg.detector.player_weights_path = str(args.player_weights)
        cfg.detector.pitch_weights_path = str(args.pitch_weights)
        if args.ball_weights:
            cfg.detector.ball_weights_path = str(args.ball_weights)
        cfg.detector.device = args.device
        cfg.detector.imgsz = args.imgsz
        cfg.detector.half = use_half
        cfg.detector.pitch_first_gating = use_pitch_first
    elif args.synthetic:
        cfg.detector.backend = "synthetic"
    else:
        cfg.detector.backend = "roboflow_api"
        cfg.detector.use_cache = not args.no_cache

    cfg.team_classifier.backend = args.team_classifier
    cfg.homography.pitch_preset = args.pitch_preset
    if args.team0_attacks == "right":
        cfg.team_classifier.team_0_attacks_right = True
    elif args.team0_attacks == "left":
        cfg.team_classifier.team_0_attacks_right = False

    cfg.render.save_video = save_video
    cfg.render.save_highlights = save_highlights
    cfg.render.video_max_height = video_height
    cfg.render.transcode_h264 = not args.no_h264
    cfg.render.max_freeze_frames = args.max_freeze_frames
    cfg.render.show_pitch_grid = args.show_pitch_grid

    pipeline = FootballCVPipeline(cfg)
    if args.synthetic:
        summary = pipeline.run_synthetic(
            output_dir=args.output_dir,
            duration_s=args.duration_s,
            fps=args.fps,
        )
    elif use_streaming:
        summary = pipeline.run_video_streaming(
            video_path=args.video,
            output_dir=args.output_dir,
            sample_fps=sample_fps,
            max_frames=args.max_frames,
            checkpoint_every=args.checkpoint_every,
            resume=args.resume,
        )
    else:
        summary = pipeline.run_video(
            video_path=args.video,
            output_dir=args.output_dir,
            max_frames=args.max_frames,
        )

    print("\n=== Analysis Complete ===")
    print(f"Output directory : {summary.output_dir.resolve()}")
    print(f"Frames processed : {summary.total_frames} (valid homography: {summary.valid_homography_frames})")
    print(f"Pass events found: {len(summary.pass_events)}")
    for ev in summary.pass_events[:25]:
        lb = " [LINE-BREAKING]" if ev.actual_is_line_breaking else ""
        print(
            f"  Event #{ev.event_id}: f{ev.release_frame}->f{ev.arrival_frame} "
            f"#{ev.passer_id}->#{ev.receiver_id} ({ev.outcome}, {ev.actual_distance_m:.1f}m, "
            f"risk={ev.actual_interception_risk*100:.0f}%, best=#{ev.best_option_receiver_id}){lb}"
        )
    if len(summary.pass_events) > 25:
        print(f"  ... ({len(summary.pass_events) - 25} more events saved in pass_events.parquet)")
    if summary.video_path:
        print(f"Annotated video  : {summary.video_path}")
    if summary.highlights_path:
        print(f"Highlights reel  : {summary.highlights_path}")
    if summary.match_report_path:
        print(f"Match report PNG : {summary.match_report_path}")
    print(f"Freeze-frame PNGs: {len(summary.freeze_frame_paths)}")
    print(f"\nInspect interactively with:\n  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()
