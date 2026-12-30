"""End-to-end Football CV Pitch Control & Passing-Lane streaming pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from .config import PipelineConfig
from .detectors import (
    BALL_CLASS_ID,
    GOALKEEPER_CLASS_ID,
    PLAYER_CLASS_ID,
    REFEREE_CLASS_ID,
    BaseDetector,
    FrameDetections,
    build_detector,
)
from .homography import PitchHomographyEstimator
from .io_export import TelemetryExporter
from .kinematics import KinematicsTracker
from .passing_lanes import PassOption, evaluate_passing_options
from .pitch_control import PitchControlSurface, compute_pitch_control
from .pitch_geometry import get_pitch_config
from .possession_events import PassEvent, PossessionAndPassDetector
from .renderer import TacticalRenderer, save_freeze_frame_figure
from .simulator import TacticalScenarioSimulator
from .team_classifier import build_team_classifier, extract_torso_crop
from .tracker import BallKalmanTracker, MultiObjectTracker


@dataclass
class PipelineRunSummary:
    """Summary returned after completing a pipeline run."""

    output_dir: Path
    total_frames: int
    valid_homography_frames: int
    pass_events: list[PassEvent]
    video_path: Optional[Path]
    parquet_paths: dict[str, Path]
    freeze_frame_paths: list[Path]


class FootballCVPipeline:
    """Orchestrates detection, tracking, homography, physics, rendering, and export."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.pitch_config = get_pitch_config(config.homography.pitch_preset)

    def _warmup_team_classifier(
        self,
        frames_and_dets: list[tuple[np.ndarray, FrameDetections]],
        classifier,
    ) -> None:
        """Fit the jersey-color/SigLIP team classifier on sampled player torso crops."""
        crops: list[np.ndarray] = []
        stride = max(1, self.config.team_classifier.warmup_stride)
        for idx in range(0, len(frames_and_dets), stride):
            frame, fdet = frames_and_dets[idx]
            det = fdet.detections
            if len(det) == 0:
                continue
            players = det[det.class_id == PLAYER_CLASS_ID]
            for xyxy in players.xyxy:
                crop = extract_torso_crop(frame, xyxy)
                if crop.size > 0:
                    crops.append(crop)
            if len(crops) >= self.config.team_classifier.max_warmup_frames * 8:
                break
        if crops:
            classifier.fit(crops)

    def run_synthetic(
        self,
        output_dir: Path,
        duration_s: float = 10.0,
        fps: float = 25.0,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        """Run the full pipeline on the built-in synthetic 11v11 tactical scenario."""
        sim = TacticalScenarioSimulator(
            pitch_config=self.pitch_config,
            fps=fps,
            duration_s=duration_s,
        )
        sim_frames = sim.generate_frames()
        pairs = [(sf.frame_bgr, sf.detections) for sf in sim_frames]
        return self._run_on_frames(
            frames_and_dets=pairs,
            fps=fps,
            output_dir=Path(output_dir),
            source_name="synthetic_11v11_buildup",
            show_progress=show_progress,
        )

    def run_video(
        self,
        video_path: Path,
        output_dir: Path,
        max_frames: Optional[int] = None,
        detector: Optional[BaseDetector] = None,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        """Run the full pipeline on a real broadcast video clip."""
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Input video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames is not None:
            total = min(total, max_frames) if total > 0 else max_frames

        det_backend = detector or build_detector(self.config.detector, self.pitch_config)

        frames_and_dets: list[tuple[np.ndarray, FrameDetections]] = []
        pbar = tqdm(total=total or None, desc="Detecting frames", disable=not show_progress)
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                fdet = det_backend.detect_frame(frame, idx)
                frames_and_dets.append((frame, fdet))
                idx += 1
                pbar.update(1)
        finally:
            pbar.close()
            cap.release()

        return self._run_on_frames(
            frames_and_dets=frames_and_dets,
            fps=fps,
            output_dir=Path(output_dir),
            source_name=video_path.name,
            show_progress=show_progress,
        )

    def _run_on_frames(
        self,
        frames_and_dets: list[tuple[np.ndarray, FrameDetections]],
        fps: float,
        output_dir: Path,
        source_name: str,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        output_dir.mkdir(parents=True, exist_ok=True)
        freeze_dir = output_dir / "freeze_frames"

        tracker = MultiObjectTracker(fps=fps)
        ball_tracker = BallKalmanTracker(self.config.kinematics, fps=fps)
        team_clf = build_team_classifier(self.config.team_classifier, device=self.config.detector.device)
        homography_est = PitchHomographyEstimator(self.config.homography, self.pitch_config)
        kinematics = KinematicsTracker(self.config.kinematics, fps=fps)
        possession_det = PossessionAndPassDetector(self.config.physics)
        renderer = TacticalRenderer(self.pitch_config, self.config.render)
        exporter = TelemetryExporter(output_dir)

        # Pass 1: Warmup team classifier on sampled jersey crops from the opening segment
        self._warmup_team_classifier(frames_and_dets[:300], team_clf)

        writer: Optional[cv2.VideoWriter] = None
        video_out_path = output_dir / "annotated.mp4" if self.config.render.save_video else None
        valid_h_frames = 0
        freeze_paths: list[Path] = []
        last_event: Optional[PassEvent] = None

        # Keep lightweight frame snapshots for freeze-frame export at pass release moments
        release_snapshots: dict[int, tuple] = {}

        iterator = tqdm(
            enumerate(frames_and_dets),
            total=len(frames_and_dets),
            desc="Analyzing & rendering",
            disable=not show_progress,
        )

        try:
            for frame_idx, (frame_bgr, fdet) in iterator:
                timestamp_s = frame_idx / max(fps, 1.0)

                # 1. Homography & bad-frame / camera-cut gating
                h_res = homography_est.update(
                    fdet.keypoints_xy, fdet.keypoints_conf, frame_bgr=frame_bgr
                )
                if h_res.is_camera_cut:
                    tracker.reset()
                    ball_tracker.reset()
                    kinematics.reset()
                    possession_det.reset()
                    renderer.reset_trails()
                    team_clf.reset_votes()
                    self._warmup_team_classifier(
                        frames_and_dets[frame_idx : frame_idx + 200], team_clf
                    )

                # 2. Multi-object tracking (players, GKs, referees)
                tracked = tracker.update(fdet.detections)

                players_kin = []
                ball_state = None
                pc_surface: Optional[PitchControlSurface] = None
                pass_options: list[PassOption] = []

                if h_res.is_valid and h_res.H_img_to_pitch is not None:
                    valid_h_frames += 1

                    # 3. Project tracked entities to FIFA metric coordinates & classify teams
                    if len(tracked) > 0 and tracked.tracker_id is not None:
                        feet_px = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        pitch_xy = PitchHomographyEstimator.transform_points(
                            feet_px, h_res.H_img_to_pitch
                        )

                        # Classify outfield players via torso color + track-ID voting
                        team_ids = np.full(len(tracked), -1, dtype=np.int32)
                        p_mask = tracked.class_id == PLAYER_CLASS_ID
                        gk_mask = tracked.class_id == GOALKEEPER_CLASS_ID

                        if np.any(p_mask):
                            p_crops = [extract_torso_crop(frame_bgr, box) for box in tracked.xyxy[p_mask]]
                            p_tids = tracked.tracker_id[p_mask]
                            p_teams = team_clf.predict_with_voting(p_crops, p_tids)
                            team_ids[p_mask] = p_teams
                            team_clf.update_attacking_direction(pitch_xy[p_mask], p_teams)

                        if np.any(gk_mask):
                            gk_teams = team_clf.resolve_goalkeepers(
                                gk_pitch_xy=pitch_xy[gk_mask],
                                player_pitch_xy=pitch_xy[p_mask] if np.any(p_mask) else np.empty((0, 2)),
                                player_team_ids=team_ids[p_mask] if np.any(p_mask) else np.array([], dtype=np.int32),
                                pitch_length=self.pitch_config.length,
                            )
                            team_ids[gk_mask] = gk_teams

                        players_kin = kinematics.update(
                            frame_idx=frame_idx,
                            tracker_ids=tracked.tracker_id,
                            class_ids=tracked.class_id,
                            team_ids=team_ids,
                            pitch_xy=pitch_xy,
                            bboxes_xyxy=tracked.xyxy,
                            feet_px=feet_px,
                        )

                    # 4. Ball projection & Kalman tracking
                    ball_det = fdet.detections[fdet.detections.class_id == BALL_CLASS_ID]
                    if len(ball_det) > 0:
                        b_px = ball_det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        b_m = PitchHomographyEstimator.transform_points(b_px, h_res.H_img_to_pitch)
                        ball_state = ball_tracker.update(
                            candidate_pitch_xy=b_m,
                            candidate_conf=ball_det.confidence,
                            candidate_pixel_xy=b_px,
                        )
                    else:
                        ball_state = ball_tracker.update(np.empty((0, 2)))

                    # 5. Spearman Physics Pitch Control
                    pc_surface = compute_pitch_control(
                        players=players_kin,
                        ball_pos=ball_state.pos if ball_state is not None else None,
                        pitch_config=self.pitch_config,
                        physics_config=self.config.physics,
                        team_0_attacks_right=team_clf.team_0_attacks_right,
                    )

                # 6. Possession & Pass-Event detection + Passing-Lane scoring
                possession, new_event = possession_det.update(frame_idx, players_kin, ball_state)
                if possession.carrier_id is not None:
                    carrier = next(
                        (p for p in players_kin if p.tracker_id == possession.carrier_id),
                        None,
                    )
                    if carrier is not None and carrier.team_id in (0, 1):
                        pass_options = evaluate_passing_options(
                            passer=carrier,
                            players=players_kin,
                            pitch_control=pc_surface,
                            pitch_config=self.pitch_config,
                            physics_config=self.config.physics,
                            attacks_right=team_clf.attacks_right(carrier.team_id),
                        )
                        possession_det.record_carrier_snapshot(frame_idx, carrier, pass_options)
                        if self.config.render.save_freeze_frames:
                            release_snapshots[frame_idx] = (players_kin, ball_state, pc_surface, pass_options)

                if new_event is not None:
                    last_event = new_event
                    if self.config.render.save_freeze_frames and new_event.release_frame in release_snapshots:
                        snap_p, snap_b, snap_pc, snap_opts = release_snapshots[new_event.release_frame]
                        fig_path = freeze_dir / f"pass_event_{new_event.event_id:02d}_f{new_event.release_frame:04d}.png"
                        lb = " | LINE-BREAKING" if new_event.actual_is_line_breaking else ""
                        title = (
                            f"Pass Event #{new_event.event_id} (Frame {new_event.release_frame}): "
                            f"#{new_event.passer_id} -> #{new_event.receiver_id} ({new_event.outcome.upper()}{lb}) | "
                            f"Actual Risk {new_event.actual_interception_risk*100:.0f}% vs Best #{new_event.best_option_receiver_id} ({new_event.best_option_risk*100:.0f}%)"
                        )
                        save_freeze_frame_figure(
                            output_path=fig_path,
                            pitch_config=self.pitch_config,
                            players=snap_p,
                            ball=snap_b,
                            pitch_control=snap_pc,
                            pass_options=snap_opts,
                            title=title,
                            actual_receiver_id=new_event.receiver_id,
                        )
                        freeze_paths.append(fig_path)

                # 7. Telemetry logging
                exporter.add_frame(
                    frame_idx=frame_idx,
                    timestamp_s=timestamp_s,
                    homography_valid=h_res.is_valid,
                    is_camera_cut=h_res.is_camera_cut,
                    num_keypoints=h_res.num_keypoints,
                    reproj_err_m=h_res.median_reproj_error_m,
                    ball_x=ball_state.x if ball_state else None,
                    ball_y=ball_state.y if ball_state else None,
                    ball_vx=ball_state.vx if ball_state else None,
                    ball_vy=ball_state.vy if ball_state else None,
                    ball_detected=ball_state.detected if ball_state else False,
                    carrier_id=possession.carrier_id,
                    possession_team=possession.team_id,
                    team0_pc_pct=pc_surface.team0_control_pct if pc_surface else None,
                    team1_pc_pct=pc_surface.team1_control_pct if pc_surface else None,
                    team0_att_third_pct=pc_surface.team0_att_third_pct if pc_surface else None,
                    team1_att_third_pct=pc_surface.team1_att_third_pct if pc_surface else None,
                    team_0_attacks_right=team_clf.team_0_attacks_right,
                )
                exporter.add_tracks(frame_idx, players_kin)
                if pass_options:
                    exporter.add_pass_options(frame_idx, pass_options)

                # 8. Composite video rendering
                if video_out_path is not None:
                    composite = renderer.render_composite(
                        frame_bgr=frame_bgr,
                        frame_idx=frame_idx,
                        players=players_kin,
                        ball=ball_state,
                        homography=h_res,
                        pitch_control=pc_surface,
                        pass_options=pass_options,
                        possession=possession,
                        recent_event=last_event,
                    )
                    if writer is None:
                        ch, cw = composite.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (cw, ch))
                    writer.write(composite)
        finally:
            if writer is not None:
                writer.release()

        metadata = {
            "source_name": source_name,
            "fps": fps,
            "total_frames": len(frames_and_dets),
            "valid_homography_frames": valid_h_frames,
            "num_pass_events": len(possession_det.events),
            "team_0_attacks_right": team_clf.team_0_attacks_right,
            "pitch_preset": self.config.homography.pitch_preset,
            "physics_config": self.config.physics.model_dump(),
        }
        parquet_paths = exporter.flush(possession_det.events, metadata)

        return PipelineRunSummary(
            output_dir=output_dir,
            total_frames=len(frames_and_dets),
            valid_homography_frames=valid_h_frames,
            pass_events=possession_det.events,
            video_path=video_out_path,
            parquet_paths=parquet_paths,
            freeze_frame_paths=freeze_paths,
        )
