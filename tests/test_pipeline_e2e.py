"""End-to-end synthetic pipeline & jersey-color team classification tests."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from pitch_control_cv.config import PipelineConfig, TeamClassifierConfig
from pitch_control_cv.pipeline import FootballCVPipeline
from pitch_control_cv.team_classifier import TorsoColorTeamClassifier


def test_torso_color_classifier_separates_jerseys_over_grass() -> None:
    rng = np.random.default_rng(7)
    crops = []
    gt_labels = []

    for label, bgr in [(0, (220, 110, 30)), (1, (45, 50, 225))]:
        for _ in range(15):
            # Grass background + centered colored torso jersey with slight noise
            img = np.full((40, 30, 3), (48, 130, 55), dtype=np.uint8)
            img[6:34, 6:24] = np.clip(
                np.array(bgr) + rng.integers(-12, 13, size=(28, 18, 3)),
                0,
                255,
            ).astype(np.uint8)
            crops.append(img)
            gt_labels.append(label)

    clf = TorsoColorTeamClassifier(TeamClassifierConfig())
    assert clf.fit(crops)
    preds = clf.predict_raw(crops)

    # KMeans labels can be inverted (0<->1); check best permutation accuracy >= 95%
    acc = max(
        float(np.mean(preds == np.array(gt_labels))),
        float(np.mean(preds != np.array(gt_labels))),
    )
    assert acc >= 0.95


def test_synthetic_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.detector.backend = "synthetic"
    cfg.team_classifier.team_0_attacks_right = True
    cfg.render.save_video = True
    cfg.render.save_freeze_frames = True

    pipeline = FootballCVPipeline(cfg)
    # 8.5s captures all 3 scripted passes (#4->#8, #8->#10, #10->#9)
    summary = pipeline.run_synthetic(
        output_dir=tmp_path / "e2e_run",
        duration_s=8.5,
        fps=20.0,
        show_progress=False,
    )

    assert summary.total_frames == 170
    assert summary.valid_homography_frames >= 165
    assert len(summary.pass_events) >= 2

    # Verify MP4 output is readable & non-empty
    assert summary.video_path is not None and summary.video_path.exists()
    cap = cv2.VideoCapture(str(summary.video_path))
    assert cap.isOpened()
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None and frame_count >= 160

    # Verify Parquet schemas & non-null tactical outputs
    frames_df = pd.read_parquet(summary.parquet_paths["frames"])
    tracks_df = pd.read_parquet(summary.parquet_paths["tracks"])
    options_df = pd.read_parquet(summary.parquet_paths["pass_options"])
    events_df = pd.read_parquet(summary.parquet_paths["pass_events"])

    assert len(frames_df) == 170
    assert frames_df["team0_pc_pct"].notna().mean() > 0.95
    assert len(tracks_df) > 1000
    assert len(options_df) > 50
    assert len(events_df) >= 2
    assert len(summary.freeze_frame_paths) >= 2
    for fp in summary.freeze_frame_paths:
        assert fp.exists() and fp.stat().st_size > 10_000
