"""Tests for Camera FOV masking, White-vs-Black CIELAB fix, refit alignment, high-signal highlights & Fast 25 FPS."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pitch_control_cv.config import PhysicsConfig, PipelineConfig, TeamClassifierConfig
from pitch_control_cv.detectors import FrameDetections
from pitch_control_cv.homography import PitchHomographyEstimator
from pitch_control_cv.kinematics import PlayerKinematics
from pitch_control_cv.pipeline import FootballCVPipeline, _is_high_signal_highlight
from pitch_control_cv.pitch_control import compute_pitch_control
from pitch_control_cv.pitch_geometry import FifaPitchConfig
from pitch_control_cv.possession_events import PassEvent
from pitch_control_cv.simulator import TacticalScenarioSimulator
from pitch_control_cv.team_classifier import TorsoColorTeamClassifier


def test_camera_fov_polygon_and_pitch_control_masking() -> None:
    """Verify visible FOV polygon isolates the camera view and prevents off-screen 100% skew."""
    pitch = FifaPitchConfig()
    # Camera sees only the left half of the pitch: x in [0, 52.5], y in [0, 68]
    src_pitch = np.array([[0.0, 0.0], [52.5, 0.0], [52.5, 68.0], [0.0, 68.0]], dtype=np.float64)
    dst_img = np.array([[100.0, 80.0], [860.0, 80.0], [940.0, 500.0], [20.0, 500.0]], dtype=np.float64)
    H_p2i, _ = cv2.findHomography(src_pitch, dst_img)
    H_i2p = np.linalg.inv(H_p2i)

    fov_poly = PitchHomographyEstimator.compute_visible_fov_polygon(H_i2p, 960, 540, pitch)
    assert fov_poly is not None and len(fov_poly) >= 4
    # FOV should cover left half (x <= ~54 m), NOT extend to x = 105 m
    assert float(fov_poly[:, 0].max()) < 58.0

    # Put Team 0 at x=15 (left) and Team 1 at x=37.5 (symmetric around x=26.25 inside FOV!)
    # Without FOV mask, Team 1 would wrongly control the entire empty right half (x=52.5..105 -> ~75%!)
    players = [
        PlayerKinematics(1, 2, 0, 15.0, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20)),
        PlayerKinematics(2, 2, 1, 37.5, 34.0, 0.0, 0.0, 0.0, (0, 0, 10, 20), (5, 20)),
    ]
    pc_unmasked = compute_pitch_control(players, None, pitch, PhysicsConfig(), fov_polygon_m=None)
    pc_masked = compute_pitch_control(players, None, pitch, PhysicsConfig(), fov_polygon_m=fov_poly)

    assert pc_unmasked.team1_control_pct > 70.0  # skewed by off-screen blind right half
    assert abs(pc_masked.team0_control_pct - 50.0) < 6.0  # balanced inside actual visible FOV!
    assert pc_masked.fov_mask is not None


def test_white_vs_black_jerseys_in_shadow_and_refit_stability() -> None:
    """Ensure dark/black jerseys in stadium shadow are NOT masked out and refits never invert IDs."""
    rng = np.random.default_rng(123)
    crops = []
    labels = []

    # Team A: Black/dark-navy jerseys in shadow (very low V: BGR ~ 16, 16, 20)
    # Team B: White jerseys in sun & mild shadow (BGR ~ 215, 218, 222)
    for lbl, bgr in [(0, (16, 16, 20)), (1, (215, 218, 222))]:
        for _ in range(18):
            img = np.full((40, 30, 3), (48, 128, 52), dtype=np.uint8)
            img[6:34, 6:24] = np.clip(
                np.array(bgr) + rng.integers(-8, 9, size=(28, 18, 3)),
                0,
                255,
            ).astype(np.uint8)
            crops.append(img)
            labels.append(lbl)

    clf = TorsoColorTeamClassifier(TeamClassifierConfig())
    assert clf.fit(crops[:24])
    preds_before = clf.predict_raw(crops)
    acc = max(float(np.mean(preds_before == np.array(labels))), float(np.mean(preds_before != np.array(labels))))
    assert acc >= 0.97

    # Refit on all crops -> canonical alignment must preserve exact Team 0 vs Team 1 assignment
    assert clf.fit(crops)
    preds_after = clf.predict_raw(crops)
    assert float(np.mean(preds_before == preds_after)) == 1.0

    # Outlier stress test: adding an extreme glare outlier must NOT collapse KMeans into 95% vs 5%
    glare = np.full((40, 30, 3), (255, 255, 255), dtype=np.uint8)
    clf2 = TorsoColorTeamClassifier(TeamClassifierConfig())
    assert clf2.fit(crops + [glare])
    preds_out = clf2.predict_raw(crops)
    counts = np.bincount(preds_out, minlength=2)
    assert counts.min() >= 14  # both teams remain cleanly populated!


def test_high_signal_highlight_filter() -> None:
    routine = PassEvent(1, 0, 15, 1, 2, 0, "completed", 7.5, 0.02, 0.4, 0, False, 2, 0.02, 0.4, False, 0.0, True)
    line_breaker = PassEvent(2, 20, 45, 2, 7, 0, "completed", 14.0, 0.05, 0.8, 2, True, 7, 0.05, 0.8, True, 0.0, True)
    long_switch = PassEvent(3, 60, 95, 6, 11, 0, "completed", 22.0, 0.14, 0.7, 1, False, 11, 0.14, 0.7, False, 0.0, True)
    short_scram = PassEvent(4, 100, 110, 4, 12, 0, "intercepted", 6.5, 0.85, 0.0, 0, False, 3, 0.05, 0.5, False, -0.5, False)

    assert not _is_high_signal_highlight(routine, min_dist_m=16.0)
    assert _is_high_signal_highlight(line_breaker, min_dist_m=16.0)
    assert _is_high_signal_highlight(long_switch, min_dist_m=16.0)
    assert not _is_high_signal_highlight(short_scram, min_dist_m=16.0)


class _BatchLookupDetector:
    """Mock detector supporting detect_batch() to verify keyframe batching & 25 FPS interpolation."""

    def __init__(self, frame_map: dict[int, FrameDetections]) -> None:
        self.frame_map = frame_map
        self.batch_calls: int = 0
        self.total_detected_frames: int = 0

    def detect_batch(self, frames_bgr, frame_idxs, run_pitch_mask=None):
        self.batch_calls += 1
        self.total_detected_frames += len(frame_idxs)
        return [self.frame_map.get(i, FrameDetections.empty()) for i in frame_idxs]

    def detect_frame(self, frame_bgr, frame_idx):
        self.total_detected_frames += 1
        return self.frame_map.get(frame_idx, FrameDetections.empty())


def test_fast_25fps_emits_full_native_fps_with_half_detections(tmp_path: Path) -> None:
    """Verify --fast-25fps calls detector only on keyframes (50%) yet emits full 25.0 FPS video."""
    pitch = FifaPitchConfig()
    sim = TacticalScenarioSimulator(pitch, fps=25.0, duration_s=5.0, frame_width=640, frame_height=360)
    sim_frames = sim.generate_frames()
    video_path = tmp_path / "sim_25fps.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
    frame_map = {}
    for sf in sim_frames:
        writer.write(sf.frame_bgr)
        frame_map[sf.frame_idx] = sf.detections
    writer.release()

    out_dir = tmp_path / "fast_25fps_out"
    cfg = PipelineConfig()
    cfg.render.save_video = True
    cfg.render.save_highlights = True
    cfg.render.video_max_height = 480
    cfg.render.transcode_h264 = False  # deterministic without requiring local ffmpeg
    cfg.team_classifier.team_0_attacks_right = True

    det = _BatchLookupDetector(frame_map)
    pipeline = FootballCVPipeline(cfg)
    summary = pipeline.run_video_fast_25fps(
        video_path=video_path,
        output_dir=out_dir,
        detect_stride=2,
        pitch_stride=4,
        pc_stride=2,
        batch_size=16,
        checkpoint_every=50,
        detector=det,
        show_progress=False,
    )

    # 125 raw frames -> detector called in batches on ~63 keyframes (50%!), NOT 125!
    assert det.batch_calls >= 2
    assert det.total_detected_frames <= 65

    # Output video MUST be full 25.0 FPS with ALL 125 frames!
    assert summary.video_path is not None and summary.video_path.exists()
    cap = cv2.VideoCapture(str(summary.video_path))
    n_out = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_fps = float(cap.get(cv2.CAP_PROP_FPS))
    ok, f0 = cap.read()
    cap.release()
    assert ok and f0 is not None
    assert abs(out_fps - 25.0) < 0.5
    assert n_out == 125
    assert f0.shape[0] == 480

    # Parquet + match report exist & FOV-masked PC is valid
    frames_df = pd.read_parquet(out_dir / "frames.parquet")
    assert len(frames_df) == det.total_detected_frames
    assert frames_df["homography_valid"].mean() > 0.95
    assert summary.match_report_path is not None and summary.match_report_path.exists()
