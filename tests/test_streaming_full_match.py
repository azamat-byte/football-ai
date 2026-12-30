"""Tests for full 90-minute streaming mode: subsampling, pitch-first gating, scramble filtering & crash/resume."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

from pitch_control_cv.config import PhysicsConfig, PipelineConfig
from pitch_control_cv.detectors import FrameDetections
from pitch_control_cv.kinematics import PlayerKinematics
from pitch_control_cv.pipeline import FootballCVPipeline
from pitch_control_cv.pitch_geometry import FifaPitchConfig
from pitch_control_cv.possession_events import PossessionAndPassDetector
from pitch_control_cv.simulator import TacticalScenarioSimulator
from pitch_control_cv.tracker import BallState


class _LookupSyntheticDetector:
    """Deterministic detector backed by pre-generated synthetic frames."""

    def __init__(self, frame_map: dict[int, FrameDetections]) -> None:
        self.frame_map = frame_map
        self.calls: list[int] = []

    def detect_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        self.calls.append(frame_idx)
        return self.frame_map.get(frame_idx, FrameDetections.empty())


def _write_synthetic_mp4(tmp_path: Path, duration_s: float = 8.0, fps: float = 25.0):
    pitch = FifaPitchConfig()
    sim = TacticalScenarioSimulator(pitch, fps=fps, duration_s=duration_s, frame_width=640, frame_height=360)
    sim_frames = sim.generate_frames()
    video_path = tmp_path / "sim_match.mp4"
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (640, 360)
    )
    frame_map: dict[int, FrameDetections] = {}
    for sf in sim_frames:
        writer.write(sf.frame_bgr)
        frame_map[sf.frame_idx] = sf.detections
    writer.release()
    return video_path, frame_map, len(sim_frames)


def test_streaming_subsampling_and_crash_resume(tmp_path: Path) -> None:
    video_path, frame_map, n_raw = _write_synthetic_mp4(tmp_path, duration_s=8.0, fps=25.0)
    assert n_raw == 200  # 8s @ 25 FPS -> 40 frames at 5 FPS (stride 5)

    out_dir = tmp_path / "streaming_resume_run"

    cfg = PipelineConfig()
    cfg.render.save_video = False
    cfg.render.save_freeze_frames = True
    cfg.team_classifier.team_0_attacks_right = True
    pipeline = FootballCVPipeline(cfg)

    # Part 1: Run first 20 sampled frames (frames 0..95) with checkpoint_every=10 -> simulates crash halfway!
    det1 = _LookupSyntheticDetector(frame_map)
    part1 = pipeline.run_video_streaming(
        video_path=video_path,
        output_dir=out_dir,
        sample_fps=5.0,
        max_frames=20,
        checkpoint_every=10,
        resume=False,
        detector=det1,
        show_progress=False,
    )
    assert part1.total_frames == 20
    assert (out_dir / "checkpoint_state.json").exists()
    assert len(list((out_dir / "chunks").glob("frames_*.parquet"))) == 2

    # Part 2: Resume seamlessly for the remaining 20 sampled frames (frames 100..195)
    det2 = _LookupSyntheticDetector(frame_map)
    part2 = pipeline.run_video_streaming(
        video_path=video_path,
        output_dir=out_dir,
        sample_fps=5.0,
        max_frames=None,
        checkpoint_every=10,
        resume=True,
        detector=det2,
        show_progress=False,
    )

    # Resumed detector should only process frames >= 100 (no redundant reprocessing!)
    assert min(det2.calls) == 100
    assert part2.total_frames == 40
    assert part2.valid_homography_frames >= 38
    assert part2.match_report_path is not None and part2.match_report_path.exists()
    assert (out_dir / "match_summary.json").exists()

    # Merged Parquet must have 40 unique strided frame indices (0, 5, 10, ..., 195)
    frames_df = pd.read_parquet(out_dir / "frames.parquet")
    assert len(frames_df) == 40
    assert frames_df["frame_idx"].is_unique
    assert frames_df["frame_idx"].tolist() == list(range(0, 200, 5))

    # Events should have strictly unique monotonic event_ids across the checkpoint boundary
    events_df = pd.read_parquet(out_dir / "pass_events.parquet")
    if len(events_df) > 0:
        assert events_df["event_id"].is_unique
        assert events_df["event_id"].is_monotonic_increasing


def test_min_pass_flight_filters_instant_tackles() -> None:
    cfg = PhysicsConfig(
        possession_hysteresis_frames=1,
        min_pass_distance_m=5.0,
        min_pass_flight_s=0.25,
    )
    det = PossessionAndPassDetector(cfg, fps=25.0)
    p0 = PlayerKinematics(1, 2, 0, 40.0, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20))
    p1 = PlayerKinematics(2, 2, 1, 46.5, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20))
    players = [p0, p1]

    # Frame 0: p0 holds ball
    det.update(0, players, BallState(40.2, 34.0, 0.0, 0.0, True, 0))
    det.record_carrier_snapshot(0, p0, [])

    # Frame 2 (0.08s < 0.25s min_pass_flight_s): instant deflection to p1 -> filtered out!
    _, ev_fast = det.update(2, players, BallState(46.5, 34.0, 0.0, 0.0, True, 0))
    assert ev_fast is None

    # Frame 12 (0.40s >= 0.25s): genuine pass back to p0 -> emitted!
    det.record_carrier_snapshot(2, p1, [])
    _, ev_real = det.update(12, players, BallState(40.2, 34.0, 0.0, 0.0, True, 0))
    assert ev_real is not None
    assert ev_real.passer_id == 2 and ev_real.receiver_id == 1


def test_pitch_first_gating_short_circuits_player_and_ball_models() -> None:
    """Verify UltralyticsDetector skips player & ball inference on close-ups (<4 keypoints)."""
    from pitch_control_cv.config import DetectorConfig
    from pitch_control_cv.detectors import UltralyticsDetector

    det = object.__new__(UltralyticsDetector)
    det.config = DetectorConfig(
        backend="ultralytics",
        pitch_first_gating=True,
        pitch_gate_min_keypoints=4,
        keypoint_confidence=0.5,
    )
    det._use_half = False
    det._last_ball_px = (500.0, 300.0)
    det.ball_model = object()
    det._ball_slicer = None

    player_called = {"count": 0}
    det.player_model = lambda *a, **kw: player_called.__setitem__("count", player_called["count"] + 1)
    # Mock pitch detector returning only 2 valid keypoints (e.g. close-up shot)
    kp_xy = np.zeros((32, 2), dtype=np.float32)
    kp_conf = np.zeros((32,), dtype=np.float32)
    kp_xy[:2] = [[100.0, 100.0], [200.0, 200.0]]
    kp_conf[:2] = [0.9, 0.9]
    det._detect_pitch_keypoints = lambda frame: (kp_xy, kp_conf)

    out = det.detect_frame(np.zeros((360, 640, 3), dtype=np.uint8), 0)
    assert player_called["count"] == 0
    assert len(out.detections) == 0
    assert out.raw_metadata.get("skipped_non_tactical") is True
    assert det._last_ball_px is None


def test_spatial_fallback_matches_reassigned_tracker_id() -> None:
    """At 5 FPS, if ByteTrack swaps receiver ID mid-pass, spatial fallback still matches the option."""
    from pitch_control_cv.passing_lanes import evaluate_passing_options

    pitch = FifaPitchConfig()
    cfg = PhysicsConfig(possession_hysteresis_frames=1, min_pass_distance_m=5.0, min_pass_flight_s=0.1)
    det = PossessionAndPassDetector(cfg, fps=5.0)

    passer = PlayerKinematics(1, 2, 0, 40.0, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20))
    recv_old = PlayerKinematics(2, 2, 0, 58.0, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20))
    # Same receiver 2 frames later with a reassigned tracker_id=99 and 1.2m displacement
    recv_new = PlayerKinematics(99, 2, 0, 59.2, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20))

    det.update(0, [passer, recv_old], BallState(40.2, 34.0, 0.0, 0.0, True, 0))
    opts = evaluate_passing_options(passer, [passer, recv_old], None, pitch, cfg, attacks_right=True)
    det.record_carrier_snapshot(0, passer, opts)

    _, ev = det.update(3, [passer, recv_new], BallState(59.0, 34.0, 0.0, 0.0, True, 0))
    assert ev is not None
    assert ev.outcome == "completed"
    assert ev.chose_top_option is True
    assert ev.actual_interception_risk == opts[0].interception_risk


def test_streaming_compact_video_and_highlights_reel(tmp_path: Path) -> None:
    """Verify --full-match streaming outputs scaled annotated.mp4 and highlights.mp4."""
    video_path, frame_map, _ = _write_synthetic_mp4(tmp_path, duration_s=8.5, fps=20.0)
    out_dir = tmp_path / "video_and_highlights"

    cfg = PipelineConfig()
    cfg.render.save_video = True
    cfg.render.save_highlights = True
    cfg.render.video_max_height = 480
    cfg.render.transcode_h264 = False  # keep test deterministic without requiring ffmpeg
    cfg.team_classifier.team_0_attacks_right = True

    pipeline = FootballCVPipeline(cfg)
    det = _LookupSyntheticDetector(frame_map)
    summary = pipeline.run_video_streaming(
        video_path=video_path,
        output_dir=out_dir,
        sample_fps=5.0,
        checkpoint_every=25,
        detector=det,
        show_progress=False,
    )

    assert summary.video_path is not None and summary.video_path.exists()
    cap = cv2.VideoCapture(str(summary.video_path))
    ok, frame = cap.read()
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert ok and frame is not None and n_vid >= 35
    assert frame.shape[0] == 480

    # At least one pass event occurs in 8.5s -> highlights.mp4 should be created and playable
    assert len(summary.pass_events) >= 1
    assert summary.highlights_path is not None and summary.highlights_path.exists()
    cap_h = cv2.VideoCapture(str(summary.highlights_path))
    ok_h, frame_h = cap_h.read()
    n_hl = int(cap_h.get(cv2.CAP_PROP_FRAME_COUNT))
    cap_h.release()
    assert ok_h and frame_h is not None and n_hl >= 5
    assert frame_h.shape[0] == 480
