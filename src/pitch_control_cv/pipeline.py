"""End-to-end Football CV Pitch Control & Passing-Lane streaming pipeline."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
import queue
import threading
import time
from typing import Iterator, Optional

import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm

from .config import KinematicsConfig, PhysicsConfig, PipelineConfig
from .detectors import (
    BALL_CLASS_ID,
    GOALKEEPER_CLASS_ID,
    PLAYER_CLASS_ID,
    REFEREE_CLASS_ID,
    BaseDetector,
    FrameDetections,
    build_detector,
)
from .homography import HomographyResult, PitchHomographyEstimator
from .io_export import TelemetryExporter
from .kinematics import KinematicsTracker, PlayerKinematics
from .passing_lanes import PassOption, evaluate_passing_options
from .pitch_control import PitchControlSurface, compute_pitch_control
from .pitch_geometry import get_pitch_config
from .possession_events import PassEvent, PossessionAndPassDetector, PossessionState
from .renderer import (
    AsyncVideoWriter,
    TacticalRenderer,
    add_highlight_banner,
    extract_highlights_from_video,
    save_freeze_frame_figure,
    save_match_summary_report,
    transcode_to_h264,
)
from .simulator import TacticalScenarioSimulator
from .team_classifier import build_team_classifier, extract_torso_crop
from .tracker import BallKalmanTracker, BallState, MultiObjectTracker


def _is_high_signal_highlight(ev: PassEvent, min_dist_m: float = 16.0) -> bool:
    """Filter highlights.mp4 to genuinely interesting tactical moments (not routine 6m side passes)."""
    if ev.actual_is_line_breaking:
        return True
    if ev.outcome == "completed" and ev.actual_distance_m >= min_dist_m and (
        ev.actual_opponents_bypassed >= 1 or ev.actual_interception_risk >= 0.10
    ):
        return True
    if ev.outcome == "intercepted" and ev.actual_distance_m >= 12.0:
        return True
    return False


def _interpolate_homography(
    h_a: HomographyResult,
    h_b: HomographyResult,
    alpha: float,
) -> HomographyResult:
    """Smoothly blend two consecutive valid homographies for intermediate 25 FPS frames."""
    if (
        not h_a.is_valid
        or not h_b.is_valid
        or h_a.H_img_to_pitch is None
        or h_b.H_img_to_pitch is None
        or h_b.is_camera_cut
    ):
        return h_a if alpha < 0.5 else h_b

    H = (1.0 - alpha) * h_a.H_img_to_pitch + alpha * h_b.H_img_to_pitch
    if abs(H[2, 2]) > 1e-8:
        H = H / H[2, 2]
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return h_a
    return HomographyResult(
        H_img_to_pitch=H,
        H_pitch_to_img=H_inv,
        is_valid=True,
        is_camera_cut=False,
        num_keypoints=h_a.num_keypoints,
        num_inliers=h_a.num_inliers,
        median_reproj_error_m=h_a.median_reproj_error_m,
        used_cached_homography=True,
    )


def _interpolate_players(
    players_a: list[PlayerKinematics],
    players_b: list[PlayerKinematics],
    alpha: float,
) -> list[PlayerKinematics]:
    """Linearly interpolate tracked player positions, velocities, bboxes, and feet at alpha in [0, 1]."""
    map_b = {p.tracker_id: p for p in players_b}
    seen: set[int] = set()
    out: list[PlayerKinematics] = []
    w0, w1 = 1.0 - alpha, alpha

    for pa in players_a:
        seen.add(pa.tracker_id)
        pb = map_b.get(pa.tracker_id)
        if pb is not None:
            bx = tuple(w0 * a + w1 * b for a, b in zip(pa.bbox_xyxy, pb.bbox_xyxy))
            fx = (w0 * pa.foot_px[0] + w1 * pb.foot_px[0], w0 * pa.foot_px[1] + w1 * pb.foot_px[1])
            vx = w0 * pa.vx + w1 * pb.vx
            vy = w0 * pa.vy + w1 * pb.vy
            out.append(
                PlayerKinematics(
                    tracker_id=pa.tracker_id,
                    class_id=pa.class_id,
                    team_id=pb.team_id,
                    x=w0 * pa.x + w1 * pb.x,
                    y=w0 * pa.y + w1 * pb.y,
                    vx=vx,
                    vy=vy,
                    speed=float(np.hypot(vx, vy)),
                    bbox_xyxy=bx,  # type: ignore[arg-type]
                    foot_px=fx,
                )
            )
        elif alpha < 0.5:
            out.append(pa)

    if alpha >= 0.5:
        for pb in players_b:
            if pb.tracker_id not in seen:
                out.append(pb)
    return out


def _interpolate_ball(
    ball_a: Optional[BallState],
    ball_b: Optional[BallState],
    alpha: float,
) -> Optional[BallState]:
    if ball_a is None and ball_b is None:
        return None
    if ball_a is None:
        return ball_b if alpha >= 0.5 else None
    if ball_b is None:
        return ball_a if alpha < 0.5 else None

    w0, w1 = 1.0 - alpha, alpha
    px = None
    if ball_a.pixel_xy is not None and ball_b.pixel_xy is not None:
        px = (
            w0 * ball_a.pixel_xy[0] + w1 * ball_b.pixel_xy[0],
            w0 * ball_a.pixel_xy[1] + w1 * ball_b.pixel_xy[1],
        )
    elif alpha < 0.5:
        px = ball_a.pixel_xy
    else:
        px = ball_b.pixel_xy

    return BallState(
        x=w0 * ball_a.x + w1 * ball_b.x,
        y=w0 * ball_a.y + w1 * ball_b.y,
        vx=w0 * ball_a.vx + w1 * ball_b.vx,
        vy=w0 * ball_a.vy + w1 * ball_b.vy,
        detected=ball_a.detected or ball_b.detected,
        frames_since_detection=min(ball_a.frames_since_detection, ball_b.frames_since_detection),
        pixel_xy=px,
    )


def _remap_pass_options(
    options: list[PassOption],
    players: list[PlayerKinematics],
) -> list[PassOption]:
    """Snap passing-lane arrow endpoints to interpolated player coordinates on intermediate frames."""
    if not options:
        return []
    pmap = {p.tracker_id: (p.x, p.y) for p in players}
    remapped: list[PassOption] = []
    for o in options:
        pxy = pmap.get(o.passer_id, o.passer_xy)
        rxy = pmap.get(o.receiver_id, o.receiver_xy)
        if pxy == o.passer_xy and rxy == o.receiver_xy:
            remapped.append(o)
        else:
            remapped.append(
                PassOption(
                    passer_id=o.passer_id,
                    receiver_id=o.receiver_id,
                    team_id=o.team_id,
                    passer_xy=pxy,
                    receiver_xy=rxy,
                    pass_distance_m=o.pass_distance_m,
                    ball_travel_time_s=o.ball_travel_time_s,
                    interception_risk=o.interception_risk,
                    completion_prob=o.completion_prob,
                    target_pitch_control=o.target_pitch_control,
                    progression_gain_m=o.progression_gain_m,
                    danger_gain=o.danger_gain,
                    opponents_bypassed=o.opponents_bypassed,
                    corridor_defenders_bypassed=o.corridor_defenders_bypassed,
                    is_line_breaking=o.is_line_breaking,
                    pass_score=o.pass_score,
                    rank=o.rank,
                    top_interceptor_id=o.top_interceptor_id,
                    pinch_point_xy=o.pinch_point_xy,
                )
            )
    return remapped


@dataclass
class _KeyframeState:
    raw_idx: int
    timestamp_s: float
    h_res: HomographyResult
    players: list[PlayerKinematics]
    ball: Optional[BallState]
    pc_surface: Optional[PitchControlSurface]
    pass_options: list[PassOption]
    possession: PossessionState
    new_event: Optional[PassEvent]
    recent_event: Optional[PassEvent]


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
    match_report_path: Optional[Path] = None
    highlights_path: Optional[Path] = None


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

    def _adapt_configs_for_fps(
        self, effective_fps: float
    ) -> tuple[KinematicsConfig, PhysicsConfig]:
        """Scale frame-count thresholds cleanly when subsampling a 25 FPS video (e.g. 5 FPS)."""
        kin = self.config.kinematics.model_copy()
        phys = self.config.physics.model_copy()
        eff = max(float(effective_fps), 1.0)

        kin.velocity_window_frames = max(
            3, min(kin.velocity_window_frames, int(round(0.6 * eff)))
        )
        kin.ball_max_occlusion_frames = max(2, int(round(0.5 * eff)))
        if eff < 20.0:
            # Allow larger per-step ball displacement when dt = 0.2s (5 FPS)
            kin.ball_gate_distance_m = max(
                kin.ball_gate_distance_m,
                kin.ball_gate_distance_m * (25.0 / eff) * 0.35,
            )
            phys.possession_hysteresis_frames = max(1, int(round(0.18 * eff)))
        return kin, phys

    def run_video_streaming(
        self,
        video_path: Path,
        output_dir: Path,
        sample_fps: Optional[float] = 5.0,
        max_frames: Optional[int] = None,
        checkpoint_every: int = 2500,
        resume: bool = False,
        detector: Optional[BaseDetector] = None,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        """Constant-RAM single-pass streaming pipeline built for full 90-minute matches.

        - Reads & processes frames sequentially without buffering video in RAM.
        - Supports ``sample_fps`` subsampling (e.g. 5 FPS = 5x speedup on 25 FPS video).
        - Uses online team-classifier warmup (fits as soon as wide-angle players appear,
          refits once stabilized, and resets cleanly on camera cuts).
        - Flushes Parquet chunks every ``checkpoint_every`` analyzed frames so runs can
          resume seamlessly via ``resume=True`` after any Colab disconnect.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Input video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        frame_stride = (
            max(1, int(round(raw_fps / sample_fps)))
            if (sample_fps is not None and sample_fps > 0 and sample_fps < raw_fps)
            else 1
        )
        effective_fps = raw_fps / frame_stride

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Resume state if requested
        start_raw_frame = 0
        next_chunk_idx = 0
        start_event_counter = 0
        if resume:
            cp = TelemetryExporter.load_checkpoint(output_dir)
            if cp is not None:
                start_raw_frame = int(cp.get("last_raw_frame", -frame_stride)) + frame_stride
                next_chunk_idx = int(cp.get("next_chunk_idx", 0))
                start_event_counter = int(cp.get("total_events", 0))
                if start_raw_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_raw_frame)

        det_backend = detector or build_detector(self.config.detector, self.pitch_config)

        def _video_frame_stream() -> Iterator[tuple[int, float, np.ndarray]]:
            raw_idx = start_raw_frame
            yielded = 0
            while True:
                if max_frames is not None and yielded >= max_frames:
                    break
                if raw_idx > start_raw_frame and frame_stride > 1:
                    # Fast grab() skips decoding intermediate frames
                    skipped_ok = True
                    for _ in range(frame_stride - 1):
                        if not cap.grab():
                            skipped_ok = False
                            break
                        raw_idx += 1
                    if not skipped_ok:
                        break
                ok, frame = cap.read()
                if not ok:
                    break
                yield raw_idx, raw_idx / max(raw_fps, 1.0), frame
                raw_idx += 1
                yielded += 1

        remaining_est = (
            max(1, (total_raw - start_raw_frame) // frame_stride)
            if total_raw > start_raw_frame
            else None
        )
        if max_frames is not None:
            remaining_est = min(remaining_est, max_frames) if remaining_est else max_frames

        try:
            return self._run_streaming_iterator(
                frame_iter=_video_frame_stream(),
                detector=det_backend,
                raw_fps=raw_fps,
                effective_fps=effective_fps,
                frame_stride=frame_stride,
                output_dir=output_dir,
                source_name=video_path.name,
                checkpoint_every=checkpoint_every,
                start_chunk_idx=next_chunk_idx,
                start_event_counter=start_event_counter,
                total_est=remaining_est,
                show_progress=show_progress,
            )
        finally:
            cap.release()

    def _run_streaming_iterator(
        self,
        frame_iter: Iterator[tuple[int, float, np.ndarray]],
        detector: BaseDetector,
        raw_fps: float,
        effective_fps: float,
        frame_stride: int,
        output_dir: Path,
        source_name: str,
        checkpoint_every: int = 2500,
        start_chunk_idx: int = 0,
        start_event_counter: int = 0,
        total_est: Optional[int] = None,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        """Core O(1)-RAM streaming loop with online warmup and chunked Parquet checkpoints."""
        output_dir.mkdir(parents=True, exist_ok=True)
        freeze_dir = output_dir / "freeze_frames"

        kin_cfg, phys_cfg = self._adapt_configs_for_fps(effective_fps)

        tracker = MultiObjectTracker(fps=effective_fps)
        ball_tracker = BallKalmanTracker(kin_cfg, fps=effective_fps)
        team_clf = build_team_classifier(
            self.config.team_classifier, device=self.config.detector.device
        )
        homography_est = PitchHomographyEstimator(self.config.homography, self.pitch_config)
        kinematics = KinematicsTracker(kin_cfg, fps=effective_fps)
        possession_det = PossessionAndPassDetector(
            phys_cfg, fps=raw_fps, start_event_counter=start_event_counter
        )
        renderer = TacticalRenderer(self.pitch_config, self.config.render)
        exporter = TelemetryExporter(output_dir)

        writer: Optional[cv2.VideoWriter] = None
        video_out_path = output_dir / "annotated.mp4" if self.config.render.save_video else None
        highlights_writer: Optional[cv2.VideoWriter] = None
        highlights_out_path = (
            output_dir / "highlights.mp4" if self.config.render.save_highlights else None
        )
        need_composite = (video_out_path is not None) or (highlights_out_path is not None)

        pre_frames = max(3, int(round(self.config.render.highlight_pre_s * effective_fps)))
        post_frames = max(2, int(round(self.config.render.highlight_post_s * effective_fps)))
        # Rolling O(1)-RAM buffer of recent composite frames for highlights reel
        highlight_ring: deque[np.ndarray] = deque(maxlen=pre_frames + 8)
        highlight_post_remaining = 0
        highlight_banner_text = ""
        highlight_clips_written = 0

        freeze_paths: list[Path] = sorted(freeze_dir.glob("*.png")) if freeze_dir.exists() else []
        max_freeze = self.config.render.max_freeze_frames

        # Online warmup crop buffer (bounded to <= 140 crops)
        warmup_crops: list[np.ndarray] = []
        warmup_finalized = False

        # Bounded ring buffer for pass-release freeze-frame snapshots (max 32 frames)
        release_snapshots: OrderedDict[int, tuple] = OrderedDict()

        chunk_idx = start_chunk_idx
        chunk_events: list[PassEvent] = []
        frames_in_chunk = 0
        last_raw_frame = -1
        last_event: Optional[PassEvent] = None

        pbar = tqdm(
            total=total_est,
            desc=f"Streaming ({effective_fps:.1f} FPS)",
            disable=not show_progress,
        )

        try:
            for raw_frame_idx, timestamp_s, frame_bgr in frame_iter:
                last_raw_frame = raw_frame_idx
                fdet = detector.detect_frame(frame_bgr, raw_frame_idx)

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
                    warmup_crops.clear()
                    warmup_finalized = False

                # 2. Multi-object tracking
                tracked = tracker.update(fdet.detections)

                players_kin = []
                ball_state = None
                pc_surface: Optional[PitchControlSurface] = None
                pass_options: list[PassOption] = []

                if h_res.is_valid and h_res.H_img_to_pitch is not None:
                    # 3. Project tracked players & online team classification
                    if len(tracked) > 0 and tracked.tracker_id is not None:
                        feet_px = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        pitch_xy = PitchHomographyEstimator.transform_points(
                            feet_px, h_res.H_img_to_pitch
                        )

                        team_ids = np.full(len(tracked), -1, dtype=np.int32)
                        p_mask = tracked.class_id == PLAYER_CLASS_ID
                        gk_mask = tracked.class_id == GOALKEEPER_CLASS_ID

                        if np.any(p_mask):
                            p_crops = [extract_torso_crop(frame_bgr, box) for box in tracked.xyxy[p_mask]]
                            if not warmup_finalized:
                                warmup_crops.extend([c for c in p_crops if c.size > 0])
                                if not team_clf.is_fitted and len(warmup_crops) >= 8:
                                    team_clf.fit(warmup_crops)
                                elif len(warmup_crops) >= 120:
                                    team_clf.fit(warmup_crops[:140])
                                    warmup_crops.clear()
                                    warmup_finalized = True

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

                        # Pass sequential step index scaled by stride so dt=1/raw_fps matches cleanly
                        players_kin = kinematics.update(
                            frame_idx=raw_frame_idx // max(frame_stride, 1),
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

                    # 5. Spearman Physics Pitch Control (masked to visible broadcast camera FOV)
                    fov_poly = (
                        PitchHomographyEstimator.compute_visible_fov_polygon(
                            h_res.H_img_to_pitch,
                            frame_bgr.shape[1],
                            frame_bgr.shape[0],
                            self.pitch_config,
                        )
                        if self.config.render.show_fov_mask
                        else None
                    )
                    pc_surface = compute_pitch_control(
                        players=players_kin,
                        ball_pos=ball_state.pos if ball_state is not None else None,
                        pitch_config=self.pitch_config,
                        physics_config=phys_cfg,
                        team_0_attacks_right=team_clf.team_0_attacks_right,
                        fov_polygon_m=fov_poly,
                    )

                # 6. Possession & Pass-Event detection
                possession, new_event = possession_det.update(raw_frame_idx, players_kin, ball_state)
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
                            physics_config=phys_cfg,
                            attacks_right=team_clf.attacks_right(carrier.team_id),
                        )
                        possession_det.record_carrier_snapshot(raw_frame_idx, carrier, pass_options)
                        if self.config.render.save_freeze_frames:
                            release_snapshots[raw_frame_idx] = (players_kin, ball_state, pc_surface, pass_options)
                            while len(release_snapshots) > 32:
                                release_snapshots.popitem(last=False)

                if new_event is not None:
                    last_event = new_event
                    chunk_events.append(new_event)
                    can_save_png = (
                        self.config.render.save_freeze_frames
                        and new_event.release_frame in release_snapshots
                        and (
                            max_freeze is None
                            or len(freeze_paths) < max_freeze
                            or new_event.actual_is_line_breaking
                        )
                    )
                    if can_save_png:
                        snap_p, snap_b, snap_pc, snap_opts = release_snapshots[new_event.release_frame]
                        fig_path = freeze_dir / f"pass_event_{new_event.event_id:03d}_f{new_event.release_frame:06d}.png"
                        lb = " | LINE-BREAKING" if new_event.actual_is_line_breaking else ""
                        title = (
                            f"Pass Event #{new_event.event_id} ({new_event.release_frame / max(raw_fps,1.0) / 60.0:.1f} min, f{new_event.release_frame}): "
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

                # 7. Log telemetry row
                exporter.add_frame(
                    frame_idx=raw_frame_idx,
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
                exporter.add_tracks(raw_frame_idx, players_kin)
                if pass_options:
                    exporter.add_pass_options(raw_frame_idx, pass_options)

                # 8. Optional compact full-match video + O(1)-RAM tactical highlights reel
                if need_composite:
                    composite = renderer.render_composite(
                        frame_bgr=frame_bgr,
                        frame_idx=raw_frame_idx,
                        players=players_kin,
                        ball=ball_state,
                        homography=h_res,
                        pitch_control=pc_surface,
                        pass_options=pass_options,
                        possession=possession,
                        recent_event=last_event,
                    )
                    if video_out_path is not None:
                        if writer is None:
                            ch, cw = composite.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_out_path), fourcc, effective_fps, (cw, ch))
                        writer.write(composite)

                    if highlights_out_path is not None:
                        if (
                            new_event is not None
                            and _is_high_signal_highlight(new_event, self.config.render.highlight_min_distance_m)
                            and (
                                highlight_clips_written < self.config.render.max_highlight_clips
                                or new_event.actual_is_line_breaking
                            )
                        ):
                            lb_tag = " [LINE-BREAKING]" if new_event.actual_is_line_breaking else ""
                            clock_min = new_event.release_frame / max(raw_fps, 1.0) / 60.0
                            highlight_banner_text = (
                                f"HIGHLIGHT #{new_event.event_id} ({clock_min:.1f}m): "
                                f"#{new_event.passer_id}->#{new_event.receiver_id} "
                                f"({new_event.outcome.upper()}, {new_event.actual_distance_m:.1f}m, "
                                f"risk {new_event.actual_interception_risk*100:.0f}%){lb_tag}"
                            )
                            if highlights_writer is None:
                                ch, cw = composite.shape[:2]
                                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                                highlights_writer = cv2.VideoWriter(
                                    str(highlights_out_path), fourcc, effective_fps, (cw, ch)
                                )
                            # Flush pre-event rolling buffer + current frame
                            for prev_comp in highlight_ring:
                                highlights_writer.write(add_highlight_banner(prev_comp, highlight_banner_text))
                            highlight_ring.clear()
                            highlights_writer.write(add_highlight_banner(composite, highlight_banner_text))
                            highlight_post_remaining = post_frames
                            highlight_clips_written += 1
                        elif highlight_post_remaining > 0 and highlights_writer is not None:
                            highlights_writer.write(add_highlight_banner(composite, highlight_banner_text))
                            highlight_post_remaining -= 1
                        else:
                            highlight_ring.append(composite)

                frames_in_chunk += 1
                pbar.update(1)

                # Periodic crash-safe checkpoint flush
                if checkpoint_every > 0 and frames_in_chunk >= checkpoint_every:
                    exporter.flush_chunk(
                        chunk_idx=chunk_idx,
                        chunk_events=chunk_events,
                        checkpoint_state={
                            "last_raw_frame": last_raw_frame,
                            "next_chunk_idx": chunk_idx + 1,
                            "total_events": possession_det._event_counter,
                            "raw_fps": raw_fps,
                            "effective_fps": effective_fps,
                            "frame_stride": frame_stride,
                        },
                    )
                    chunk_events.clear()
                    chunk_idx += 1
                    frames_in_chunk = 0
        finally:
            pbar.close()
            if writer is not None:
                writer.release()
            if highlights_writer is not None:
                highlights_writer.release()

        # Transcode to compact web-ready H.264 if ffmpeg is available
        if self.config.render.transcode_h264:
            if video_out_path is not None and video_out_path.exists():
                transcode_to_h264(video_out_path)
            if highlights_out_path is not None and highlights_out_path.exists():
                transcode_to_h264(highlights_out_path)

        final_highlights_path = (
            highlights_out_path
            if (highlights_out_path is not None and highlights_out_path.exists())
            else None
        )

        # Flush any trailing frames in final chunk
        if frames_in_chunk > 0 or chunk_events:
            exporter.flush_chunk(
                chunk_idx=chunk_idx,
                chunk_events=chunk_events,
                checkpoint_state={
                    "last_raw_frame": last_raw_frame,
                    "next_chunk_idx": chunk_idx + 1,
                    "total_events": possession_det._event_counter,
                    "raw_fps": raw_fps,
                    "effective_fps": effective_fps,
                    "frame_stride": frame_stride,
                    "completed": True,
                },
            )

        metadata = {
            "source_name": source_name,
            "mode": "streaming",
            "raw_fps": raw_fps,
            "fps": effective_fps,
            "frame_stride": frame_stride,
            "team_0_attacks_right": team_clf.team_0_attacks_right,
            "pitch_preset": self.config.homography.pitch_preset,
            "physics_config": phys_cfg.model_dump(),
        }
        parquet_paths, frames_df, events_df = exporter.merge_chunks_and_finalize(metadata)

        # Generate full-match 3-panel tactical summary report PNG
        report_path = save_match_summary_report(
            output_path=output_dir / "match_report.png",
            frames_df=frames_df,
            events_df=events_df,
            title=f"Match Tactical Report — {source_name}",
        )

        # Reconstruct PassEvent list from merged events_df (coercing pandas NaN -> None)
        merged_events: list[PassEvent] = []
        if len(events_df) > 0:
            for row in events_df.to_dict(orient="records"):
                clean_row = {
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in row.items()
                }
                if clean_row.get("best_option_receiver_id") is not None:
                    clean_row["best_option_receiver_id"] = int(clean_row["best_option_receiver_id"])
                merged_events.append(PassEvent(**clean_row))

        return PipelineRunSummary(
            output_dir=output_dir,
            total_frames=int(len(frames_df)),
            valid_homography_frames=int(frames_df["homography_valid"].sum()) if len(frames_df) else 0,
            pass_events=merged_events,
            video_path=video_out_path,
            parquet_paths=parquet_paths,
            freeze_frame_paths=freeze_paths,
            match_report_path=report_path,
            highlights_path=final_highlights_path,
        )

    def run_video_fast_25fps(
        self,
        video_path: Path,
        output_dir: Path,
        detect_stride: int = 3,
        pitch_stride: int = 6,
        pc_stride: int = 2,
        batch_size: int = 16,
        max_frames: Optional[int] = None,
        checkpoint_every: int = 1500,
        resume: bool = False,
        detector: Optional[BaseDetector] = None,
        show_progress: bool = True,
    ) -> PipelineRunSummary:
        """High-throughput GPU-batched pipeline emitting TRUE silky 25 FPS video at ~25+ FPS speed!

        Architecture:
          1. Reads raw video in constant-RAM windows (``batch_size * detect_stride`` frames).
          2. Pre-scans lightweight 160x90 HSV histograms for hard camera cuts so cuts ALWAYS
             trigger fresh pitch+player keyframes and multi-frame team-classifier re-warmup.
          3. Runs GPU-batched FP16 ``detect_batch()`` on player keyframes (every ``detect_stride``
             frames) and pitch keyframes (every ``pitch_stride`` frames).
          4. Runs ByteTrack, White/Black-safe CIELAB or cached GPU SigLIP, metric kinematics,
             FOV-masked Spearman Pitch Control (every ``pc_stride`` keyframes), and passing lanes.
          5. Smoothly interpolates homographies, tracked players, ball, and passing lanes across
             every intermediate frame -> streams FULL native 25 FPS frames to ``AsyncVideoWriter``
             (NVENC / libx264 ultrafast pipe) plus high-signal ``highlights.mp4``.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Input video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        detect_stride = max(1, int(detect_stride))
        pitch_stride = max(detect_stride, int(pitch_stride))
        pc_stride = max(1, int(pc_stride))
        kf_fps = raw_fps / detect_stride

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        freeze_dir = output_dir / "freeze_frames"
        if not resume and freeze_dir.exists():
            for old_png in freeze_dir.glob("*.png"):
                old_png.unlink(missing_ok=True)

        start_raw_frame = 0
        next_chunk_idx = 0
        start_event_counter = 0
        if resume:
            cp = TelemetryExporter.load_checkpoint(output_dir)
            if cp is not None:
                start_raw_frame = int(cp.get("last_raw_frame", -1)) + 1
                next_chunk_idx = int(cp.get("next_chunk_idx", 0))
                start_event_counter = int(cp.get("total_events", 0))
                if start_raw_frame > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, start_raw_frame)

        det_backend = detector or build_detector(self.config.detector, self.pitch_config)
        kin_cfg, phys_cfg = self._adapt_configs_for_fps(kf_fps)

        tracker = MultiObjectTracker(fps=kf_fps)
        ball_tracker = BallKalmanTracker(kin_cfg, fps=kf_fps)
        team_clf = build_team_classifier(
            self.config.team_classifier, device=self.config.detector.device
        )
        homography_est = PitchHomographyEstimator(self.config.homography, self.pitch_config)
        kinematics = KinematicsTracker(kin_cfg, fps=kf_fps)
        possession_det = PossessionAndPassDetector(
            phys_cfg, fps=raw_fps, start_event_counter=start_event_counter
        )
        renderer = TacticalRenderer(self.pitch_config, self.config.render)
        exporter = TelemetryExporter(output_dir)

        video_out_path = output_dir / "annotated.mp4" if self.config.render.save_video else None
        highlights_out_path = (
            output_dir / "highlights.mp4" if self.config.render.save_highlights else None
        )
        # When annotated.mp4 is written, extract highlights.mp4 post-loop (zero competing encoders!)
        inline_highlights = (highlights_out_path is not None) and (video_out_path is None)
        need_composite = (video_out_path is not None) or inline_highlights

        writer: Optional[AsyncVideoWriter] = None
        highlights_writer: Optional[AsyncVideoWriter] = None
        highlight_intervals_s: list[tuple[float, float]] = []

        pre_frames = max(10, int(round(self.config.render.highlight_pre_s * raw_fps)))
        post_frames = max(10, int(round(self.config.render.highlight_post_s * raw_fps)))
        highlight_ring: deque[np.ndarray] = deque(maxlen=pre_frames + 10)
        highlight_post_remaining = 0
        highlight_banner_text = ""
        highlight_clips_written = 0

        freeze_paths: list[Path] = sorted(freeze_dir.glob("*.png")) if (resume and freeze_dir.exists()) else []
        pending_freeze_jobs: list[tuple] = []
        max_freeze = self.config.render.max_freeze_frames
        release_snapshots: OrderedDict[int, tuple] = OrderedDict()

        # Pre-cut detector histogram state (runs on raw 25 FPS frames before batching)
        prev_cut_hist: Optional[np.ndarray] = None

        def _is_raw_cut(frame_bgr: np.ndarray) -> bool:
            nonlocal prev_cut_hist
            small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist)
            cut = False
            if prev_cut_hist is not None:
                dist = float(cv2.compareHist(prev_cut_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                cut = dist > self.config.homography.cut_hist_threshold
            prev_cut_hist = hist
            return cut

        def _write_output_frame(
            frame_bgr: np.ndarray,
            raw_idx: int,
            h_res: HomographyResult,
            players: list[PlayerKinematics],
            ball: Optional[BallState],
            pc_surf: Optional[PitchControlSurface],
            pass_opts: list[PassOption],
            poss: PossessionState,
            new_ev: Optional[PassEvent],
            rec_ev: Optional[PassEvent],
        ) -> None:
            nonlocal writer, highlights_writer, highlight_post_remaining, highlight_banner_text, highlight_clips_written
            if not need_composite:
                return
            composite = renderer.render_composite(
                frame_bgr=frame_bgr,
                frame_idx=raw_idx,
                players=players,
                ball=ball,
                homography=h_res,
                pitch_control=pc_surf,
                pass_options=pass_opts,
                possession=poss,
                recent_event=rec_ev,
            )
            if video_out_path is not None:
                if writer is None:
                    ch, cw = composite.shape[:2]
                    writer = AsyncVideoWriter(
                        video_out_path,
                        fps=raw_fps,
                        width=cw,
                        height=ch,
                        use_h264=self.config.render.transcode_h264,
                    )
                writer.write(composite)

            if highlights_out_path is not None:
                is_hl = (
                    new_ev is not None
                    and _is_high_signal_highlight(new_ev, self.config.render.highlight_min_distance_m)
                    and (
                        highlight_clips_written < self.config.render.max_highlight_clips
                        or new_ev.actual_is_line_breaking
                    )
                )
                if is_hl and not inline_highlights:
                    t_rel = new_ev.release_frame / max(raw_fps, 1.0)
                    t_arr = new_ev.arrival_frame / max(raw_fps, 1.0)
                    highlight_intervals_s.append((
                        max(0.0, t_rel - self.config.render.highlight_pre_s),
                        t_arr + self.config.render.highlight_post_s,
                    ))
                    highlight_clips_written += 1
                elif inline_highlights:
                    if is_hl:
                        lb_tag = " [LINE-BREAKING]" if new_ev.actual_is_line_breaking else ""
                        clock_min = new_ev.release_frame / max(raw_fps, 1.0) / 60.0
                        highlight_banner_text = (
                            f"HIGHLIGHT #{new_ev.event_id} ({clock_min:.1f}m): "
                            f"#{new_ev.passer_id}->#{new_ev.receiver_id} "
                            f"({new_ev.outcome.upper()}, {new_ev.actual_distance_m:.1f}m, "
                            f"risk {new_ev.actual_interception_risk*100:.0f}%){lb_tag}"
                        )
                        if highlights_writer is None:
                            ch, cw = composite.shape[:2]
                            highlights_writer = AsyncVideoWriter(
                                highlights_out_path,
                                fps=raw_fps,
                                width=cw,
                                height=ch,
                                use_h264=self.config.render.transcode_h264,
                            )
                        for prev_comp in highlight_ring:
                            highlights_writer.write(add_highlight_banner(prev_comp, highlight_banner_text))
                        highlight_ring.clear()
                        highlights_writer.write(add_highlight_banner(composite, highlight_banner_text))
                        highlight_post_remaining = post_frames
                        highlight_clips_written += 1
                    elif highlight_post_remaining > 0 and highlights_writer is not None:
                        highlights_writer.write(add_highlight_banner(composite, highlight_banner_text))
                        highlight_post_remaining -= 1
                    else:
                        highlight_ring.append(composite)

        def _warmup_segment_from_batch(
            kf_frames: list[np.ndarray],
            kf_dets: list[FrameDetections],
        ) -> None:
            crops: list[np.ndarray] = []
            for f_bgr, fdet in zip(kf_frames, kf_dets):
                if len(fdet.detections) == 0:
                    continue
                p_det = fdet.detections[fdet.detections.class_id == PLAYER_CLASS_ID]
                for xyxy in p_det.xyxy:
                    c = extract_torso_crop(f_bgr, xyxy)
                    if c.size > 0:
                        crops.append(c)
                if len(crops) >= 160:
                    break
            if len(crops) >= 8:
                team_clf.fit(crops)

        remaining_raw = (total_raw - start_raw_frame) if total_raw > start_raw_frame else None
        if max_frames is not None:
            remaining_raw = min(remaining_raw, max_frames) if remaining_raw else max_frames

        window_raw_size = max(detect_stride * max(batch_size, 1), detect_stride * 4)
        pbar = tqdm(
            total=remaining_raw,
            desc=f"Fast 25 FPS (d={detect_stride}, p={pitch_stride})",
            disable=not show_progress,
        )

        # Stage 1 Prefetch Thread: overlaps VideoDecode + GPU detect_batch(window W+1)
        # with Stage 2 (CPU tracking/physics/render of window W) & Stage 3 (AsyncVideoWriter)!
        prefetch_q: queue.Queue = queue.Queue(maxsize=2)
        prefetch_err: list[BaseException] = []
        stop_prefetch = threading.Event()
        stage_timers = {"gpu_detect_s": 0.0, "cpu_render_s": 0.0, "t_start": time.perf_counter()}

        def _prefetch_worker() -> None:
            raw_cursor = start_raw_frame
            raw_read_total = 0
            try:
                while not stop_prefetch.is_set():
                    win_frames: list[tuple[int, np.ndarray, bool]] = []
                    while len(win_frames) < window_raw_size:
                        if max_frames is not None and raw_read_total >= max_frames:
                            break
                        ok, frame = cap.read()
                        if not ok:
                            break
                        is_cut = _is_raw_cut(frame)
                        win_frames.append((raw_cursor, frame, is_cut))
                        raw_cursor += 1
                        raw_read_total += 1

                    if not win_frames:
                        break

                    if any(ic for _, _, ic in win_frames) and hasattr(det_backend, "reset_ball_roi"):
                        det_backend.reset_ball_roi()  # type: ignore[attr-defined]

                    kf_local_idxs: list[int] = []
                    run_pitch_mask: list[bool] = []
                    for li, (r_idx, _, is_cut) in enumerate(win_frames):
                        is_last_overall = (
                            (max_frames is not None and (raw_read_total - len(win_frames) + li + 1) >= max_frames)
                            or (total_raw > 0 and r_idx == total_raw - 1)
                        )
                        if is_cut or (r_idx % detect_stride == 0) or is_last_overall:
                            kf_local_idxs.append(li)
                            need_pitch = is_cut or (r_idx % pitch_stride == 0) or (r_idx == start_raw_frame)
                            run_pitch_mask.append(need_pitch)

                    kf_imgs = [win_frames[li][1] for li in kf_local_idxs]
                    kf_ridxs = [win_frames[li][0] for li in kf_local_idxs]

                    t_d0 = time.perf_counter()
                    if hasattr(det_backend, "detect_batch"):
                        kf_dets = det_backend.detect_batch(  # type: ignore[attr-defined]
                            kf_imgs, kf_ridxs, run_pitch_mask=run_pitch_mask
                        )
                    else:
                        kf_dets = [det_backend.detect_frame(img, ridx) for img, ridx in zip(kf_imgs, kf_ridxs)]
                    stage_timers["gpu_detect_s"] += time.perf_counter() - t_d0

                    prefetch_q.put((win_frames, kf_local_idxs, run_pitch_mask, kf_imgs, kf_dets))
            except BaseException as exc:  # pragma: no cover
                prefetch_err.append(exc)
            finally:
                prefetch_q.put(None)

        prefetch_thread = threading.Thread(target=_prefetch_worker, daemon=True)
        prefetch_thread.start()

        prev_kf: Optional[_KeyframeState] = None
        pending_inter_frames: list[tuple[int, np.ndarray]] = []
        last_pc_surface: Optional[PitchControlSurface] = None
        last_h_res = HomographyResult(None, None, False, False, 0, 0, float("nan"))
        last_event: Optional[PassEvent] = None
        kf_counter = 0
        chunk_idx = next_chunk_idx
        chunk_events: list[PassEvent] = []
        kfs_in_chunk = 0
        last_raw_written = start_raw_frame - 1
        emitted_video_frames = 0

        try:
            while True:
                item = prefetch_q.get()
                if item is None:
                    if prefetch_err:
                        raise prefetch_err[0]
                    break
                win_frames, kf_local_idxs, run_pitch_mask, kf_imgs, kf_dets = item

                # Opening multi-frame warmup (avoids any 1-frame color glitch on frame 0!)
                if not team_clf.is_fitted:
                    _warmup_segment_from_batch(kf_imgs, kf_dets)

                kf_lookup = {
                    kf_local_idxs[j]: (j, kf_dets[j], run_pitch_mask[j])
                    for j in range(len(kf_local_idxs))
                }

                # Walk raw frames in the window, emitting smooth interpolated 25 FPS frames
                t_c0 = time.perf_counter()
                for li, (r_idx, frame_bgr, pre_cut) in enumerate(win_frames):
                    if li not in kf_lookup:
                        pending_inter_frames.append((r_idx, frame_bgr))
                        continue

                    j_pos, fdet, ran_pitch = kf_lookup[li]
                    ts_s = r_idx / max(raw_fps, 1.0)

                    # Homography update FIRST so both histogram cuts AND homography-jump cuts trigger full reset!
                    if pre_cut:
                        homography_est.reset()
                    if ran_pitch:
                        h_res = homography_est.update(
                            fdet.keypoints_xy, fdet.keypoints_conf, frame_bgr=None
                        )
                        if pre_cut:
                            h_res.is_camera_cut = True
                        last_h_res = h_res
                    else:
                        h_res = HomographyResult(
                            H_img_to_pitch=last_h_res.H_img_to_pitch,
                            H_pitch_to_img=last_h_res.H_pitch_to_img,
                            is_valid=last_h_res.is_valid,
                            is_camera_cut=False,
                            num_keypoints=last_h_res.num_keypoints,
                            num_inliers=last_h_res.num_inliers,
                            median_reproj_error_m=last_h_res.median_reproj_error_m,
                            used_cached_homography=True,
                        )

                    # Trigger clean tracker + team-classifier reset on EITHER histogram cut OR homography-jump cut!
                    if pre_cut or h_res.is_camera_cut:
                        if prev_kf is not None:
                            for inter_idx, inter_bgr in pending_inter_frames:
                                _write_output_frame(
                                    inter_bgr, inter_idx, prev_kf.h_res, prev_kf.players,
                                    prev_kf.ball, prev_kf.pc_surface, prev_kf.pass_options,
                                    prev_kf.possession, None, prev_kf.recent_event,
                                )
                                emitted_video_frames += 1
                                pbar.update(1)
                        pending_inter_frames.clear()
                        prev_kf = None
                        last_pc_surface = None
                        tracker.reset()
                        ball_tracker.reset()
                        kinematics.reset()
                        possession_det.reset()
                        renderer.reset_trails()
                        team_clf.reset_votes()
                        # Multi-frame post-cut warmup from remaining keyframes in this window!
                        _warmup_segment_from_batch(kf_imgs[j_pos:], kf_dets[j_pos:])

                    tracked = tracker.update(fdet.detections)
                    players_kin: list[PlayerKinematics] = []
                    ball_state: Optional[BallState] = None
                    pc_surface: Optional[PitchControlSurface] = None
                    pass_options: list[PassOption] = []

                    if h_res.is_valid and h_res.H_img_to_pitch is not None:
                        if len(tracked) > 0 and tracked.tracker_id is not None:
                            feet_px = tracked.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                            pitch_xy = PitchHomographyEstimator.transform_points(
                                feet_px, h_res.H_img_to_pitch
                            )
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
                                frame_idx=kf_counter,
                                tracker_ids=tracked.tracker_id,
                                class_ids=tracked.class_id,
                                team_ids=team_ids,
                                pitch_xy=pitch_xy,
                                bboxes_xyxy=tracked.xyxy,
                                feet_px=feet_px,
                            )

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

                        if (kf_counter % pc_stride == 0) or (last_pc_surface is None):
                            fov_poly = (
                                PitchHomographyEstimator.compute_visible_fov_polygon(
                                    h_res.H_img_to_pitch,
                                    frame_bgr.shape[1],
                                    frame_bgr.shape[0],
                                    self.pitch_config,
                                )
                                if self.config.render.show_fov_mask
                                else None
                            )
                            pc_surface = compute_pitch_control(
                                players=players_kin,
                                ball_pos=ball_state.pos if ball_state is not None else None,
                                pitch_config=self.pitch_config,
                                physics_config=phys_cfg,
                                team_0_attacks_right=team_clf.team_0_attacks_right,
                                fov_polygon_m=fov_poly,
                            )
                            last_pc_surface = pc_surface
                        else:
                            pc_surface = last_pc_surface

                    possession, new_event = possession_det.update(r_idx, players_kin, ball_state)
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
                                physics_config=phys_cfg,
                                attacks_right=team_clf.attacks_right(carrier.team_id),
                            )
                            possession_det.record_carrier_snapshot(r_idx, carrier, pass_options)
                            if self.config.render.save_freeze_frames:
                                release_snapshots[r_idx] = (players_kin, ball_state, pc_surface, pass_options)
                                while len(release_snapshots) > 36:
                                    release_snapshots.popitem(last=False)

                    if new_event is not None:
                        last_event = new_event
                        chunk_events.append(new_event)
                        can_save_png = (
                            self.config.render.save_freeze_frames
                            and new_event.release_frame in release_snapshots
                            and (
                                max_freeze is None
                                or len(freeze_paths) < max_freeze
                                or new_event.actual_is_line_breaking
                            )
                        )
                        if can_save_png:
                            snap_p, snap_b, snap_pc, snap_opts = release_snapshots[new_event.release_frame]
                            fig_path = freeze_dir / f"pass_event_{new_event.event_id:03d}_f{new_event.release_frame:06d}.png"
                            lb = " | LINE-BREAKING" if new_event.actual_is_line_breaking else ""
                            title = (
                                f"Pass Event #{new_event.event_id} ({new_event.release_frame / max(raw_fps,1.0) / 60.0:.1f} min, f{new_event.release_frame}): "
                                f"#{new_event.passer_id} -> #{new_event.receiver_id} ({new_event.outcome.upper()}{lb}) | "
                                f"Actual Risk {new_event.actual_interception_risk*100:.0f}% vs Best #{new_event.best_option_receiver_id} ({new_event.best_option_risk*100:.0f}%)"
                            )
                            # Defer matplotlib rendering until after the 25 FPS video loop finishes!
                            pending_freeze_jobs.append((fig_path, snap_p, snap_b, snap_pc, snap_opts, title, new_event.receiver_id))
                            freeze_paths.append(fig_path)

                    curr_kf = _KeyframeState(
                        raw_idx=r_idx,
                        timestamp_s=ts_s,
                        h_res=h_res,
                        players=players_kin,
                        ball=ball_state,
                        pc_surface=pc_surface,
                        pass_options=pass_options,
                        possession=possession,
                        new_event=new_event,
                        recent_event=last_event,
                    )

                    # Interpolate & emit all intermediate 25 FPS frames between prev_kf and curr_kf!
                    if pending_inter_frames:
                        span = max(1, curr_kf.raw_idx - (prev_kf.raw_idx if prev_kf else curr_kf.raw_idx))
                        for inter_idx, inter_bgr in pending_inter_frames:
                            if prev_kf is not None and not curr_kf.h_res.is_camera_cut:
                                alpha = float(np.clip((inter_idx - prev_kf.raw_idx) / span, 0.0, 1.0))
                                h_i = _interpolate_homography(prev_kf.h_res, curr_kf.h_res, alpha)
                                p_i = _interpolate_players(prev_kf.players, curr_kf.players, alpha)
                                b_i = _interpolate_ball(prev_kf.ball, curr_kf.ball, alpha)
                                opts_i = _remap_pass_options(
                                    prev_kf.pass_options if alpha < 0.5 else curr_kf.pass_options,
                                    p_i,
                                )
                                _write_output_frame(
                                    inter_bgr, inter_idx, h_i, p_i, b_i,
                                    prev_kf.pc_surface or curr_kf.pc_surface,
                                    opts_i,
                                    prev_kf.possession if alpha < 0.5 else curr_kf.possession,
                                    None,
                                    prev_kf.recent_event,
                                )
                            else:
                                _write_output_frame(
                                    inter_bgr, inter_idx, curr_kf.h_res, curr_kf.players,
                                    curr_kf.ball, curr_kf.pc_surface, curr_kf.pass_options,
                                    curr_kf.possession, None, curr_kf.recent_event,
                                )
                            emitted_video_frames += 1
                            pbar.update(1)
                        pending_inter_frames.clear()

                    # Emit the keyframe itself at native 25 FPS
                    _write_output_frame(
                        frame_bgr, r_idx, curr_kf.h_res, curr_kf.players, curr_kf.ball,
                        curr_kf.pc_surface, curr_kf.pass_options, curr_kf.possession,
                        curr_kf.new_event, curr_kf.recent_event,
                    )
                    emitted_video_frames += 1
                    pbar.update(1)

                    exporter.add_frame(
                        frame_idx=r_idx,
                        timestamp_s=ts_s,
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
                    exporter.add_tracks(r_idx, players_kin)
                    if pass_options:
                        exporter.add_pass_options(r_idx, pass_options)

                    prev_kf = curr_kf
                    last_raw_written = r_idx
                    kf_counter += 1
                    kfs_in_chunk += 1

                    if checkpoint_every > 0 and kfs_in_chunk >= checkpoint_every:
                        exporter.flush_chunk(
                            chunk_idx=chunk_idx,
                            chunk_events=chunk_events,
                            checkpoint_state={
                                "last_raw_frame": last_raw_written,
                                "next_chunk_idx": chunk_idx + 1,
                                "total_events": possession_det._event_counter,
                                "raw_fps": raw_fps,
                                "effective_fps": kf_fps,
                                "detect_stride": detect_stride,
                            },
                        )
                        chunk_events.clear()
                        chunk_idx += 1
                        kfs_in_chunk = 0
                stage_timers["cpu_render_s"] += time.perf_counter() - t_c0

            # Flush any trailing non-keyframe frames
            if pending_inter_frames and prev_kf is not None:
                for inter_idx, inter_bgr in pending_inter_frames:
                    _write_output_frame(
                        inter_bgr, inter_idx, prev_kf.h_res, prev_kf.players,
                        prev_kf.ball, prev_kf.pc_surface, prev_kf.pass_options,
                        prev_kf.possession, None, prev_kf.recent_event,
                    )
                    emitted_video_frames += 1
                    pbar.update(1)
                pending_inter_frames.clear()
        finally:
            stop_prefetch.set()
            prefetch_thread.join(timeout=5.0)
            pbar.close()
            cap.release()
            codec_used = writer.codec_name if writer is not None else "none"
            if writer is not None:
                writer.release()
            if highlights_writer is not None:
                highlights_writer.release()

        wall_s = time.perf_counter() - stage_timers["t_start"]

        # Fast post-loop highlights extraction from annotated.mp4 (zero CPU contention during loop!)
        if highlights_out_path is not None and not inline_highlights and video_out_path is not None and video_out_path.exists():
            if not highlight_intervals_s and possession_det.events:
                # Fallback: top-3 longest passes so short clips still get a crisp highlights reel
                top_evs = sorted(possession_det.events, key=lambda e: e.actual_distance_m, reverse=True)[:3]
                for ev in top_evs:
                    highlight_intervals_s.append((
                        max(0.0, ev.release_frame / max(raw_fps, 1.0) - self.config.render.highlight_pre_s),
                        ev.arrival_frame / max(raw_fps, 1.0) + self.config.render.highlight_post_s,
                    ))
            extract_highlights_from_video(
                source_video=video_out_path,
                output_path=highlights_out_path,
                intervals_s=highlight_intervals_s,
                fps=raw_fps,
            )

        # Render deferred freeze-frame PNGs at crisp 110 DPI
        for fig_path, snap_p, snap_b, snap_pc, snap_opts, title, actual_recv in pending_freeze_jobs:
            save_freeze_frame_figure(
                output_path=fig_path,
                pitch_config=self.pitch_config,
                players=snap_p,
                ball=snap_b,
                pitch_control=snap_pc,
                pass_options=snap_opts,
                title=title,
                actual_receiver_id=actual_recv,
                dpi=110,
            )

        if show_progress:
            print(
                f"[Timing] loop_wall={wall_s:.1f}s ({emitted_video_frames / max(wall_s, 1e-6):.1f} output FPS) | "
                f"gpu_detect={stage_timers['gpu_detect_s']:.1f}s | cpu_track_render={stage_timers['cpu_render_s']:.1f}s | "
                f"encoder={codec_used}"
            )

        if kfs_in_chunk > 0 or chunk_events:
            exporter.flush_chunk(
                chunk_idx=chunk_idx,
                chunk_events=chunk_events,
                checkpoint_state={
                    "last_raw_frame": last_raw_written,
                    "next_chunk_idx": chunk_idx + 1,
                    "total_events": possession_det._event_counter,
                    "raw_fps": raw_fps,
                    "effective_fps": kf_fps,
                    "detect_stride": detect_stride,
                    "completed": True,
                },
            )

        final_highlights_path = (
            highlights_out_path
            if (highlights_out_path is not None and highlights_out_path.exists())
            else None
        )
        metadata = {
            "source_name": video_path.name,
            "mode": "fast_25fps",
            "raw_fps": raw_fps,
            "fps": raw_fps,
            "keyframe_fps": kf_fps,
            "detect_stride": detect_stride,
            "pitch_stride": pitch_stride,
            "pc_stride": pc_stride,
            "team_0_attacks_right": team_clf.team_0_attacks_right,
            "pitch_preset": self.config.homography.pitch_preset,
            "physics_config": phys_cfg.model_dump(),
        }
        parquet_paths, frames_df, events_df = exporter.merge_chunks_and_finalize(metadata)

        report_path = save_match_summary_report(
            output_path=output_dir / "match_report.png",
            frames_df=frames_df,
            events_df=events_df,
            title=f"Match Tactical Report — {video_path.name}",
        )

        merged_events: list[PassEvent] = []
        if len(events_df) > 0:
            for row in events_df.to_dict(orient="records"):
                clean_row = {
                    k: (None if isinstance(v, float) and np.isnan(v) else v)
                    for k, v in row.items()
                }
                if clean_row.get("best_option_receiver_id") is not None:
                    clean_row["best_option_receiver_id"] = int(clean_row["best_option_receiver_id"])
                merged_events.append(PassEvent(**clean_row))

        return PipelineRunSummary(
            output_dir=output_dir,
            total_frames=int(len(frames_df)),
            valid_homography_frames=int(frames_df["homography_valid"].sum()) if len(frames_df) else 0,
            pass_events=merged_events,
            video_path=video_out_path,
            parquet_paths=parquet_paths,
            freeze_frame_paths=freeze_paths,
            match_report_path=report_path,
            highlights_path=final_highlights_path,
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
        possession_det = PossessionAndPassDetector(self.config.physics, fps=fps)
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

        if self.config.render.transcode_h264 and video_out_path is not None and video_out_path.exists():
            transcode_to_h264(video_out_path)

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
