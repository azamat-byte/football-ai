"""Multi-object ByteTrack player tracking and 2D Kalman ball tracker with occlusion bridging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import supervision as sv

from .config import KinematicsConfig
from .detectors import BALL_CLASS_ID


@dataclass
class BallState:
    """Estimated ball state in pitch meters (and optional pixel anchor)."""

    x: float
    y: float
    vx: float
    vy: float
    detected: bool
    frames_since_detection: int
    pixel_xy: Optional[tuple[float, float]] = None

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float32)

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=np.float32)

    @property
    def speed(self) -> float:
        return float(np.hypot(self.vx, self.vy))


class MultiObjectTracker:
    """Wraps supervision.ByteTrack for persistent player, GK, and referee IDs."""

    def __init__(self, fps: float = 25.0) -> None:
        self.fps = fps
        self._tracker = self._create_tracker(fps)

    @staticmethod
    def _create_tracker(fps: float) -> sv.ByteTrack:
        # Loosen IoU matching threshold at low sample FPS (e.g. 5 FPS) where players move further per step
        match_thresh = 0.92 if fps < 12.0 else 0.80
        min_consec = 1 if fps < 12.0 else 2
        try:
            return sv.ByteTrack(
                frame_rate=int(round(fps)),
                minimum_matching_threshold=match_thresh,
                minimum_consecutive_frames=min_consec,
            )
        except TypeError:
            return sv.ByteTrack(frame_rate=int(round(fps)))

    def reset(self) -> None:
        """Reset tracker state cleanly after a hard camera cut."""
        self._tracker = self._create_tracker(self.fps)

    def update(self, detections: sv.Detections) -> sv.Detections:
        """Track non-ball entities and return detections with populated tracker_id."""
        if len(detections) == 0:
            return sv.Detections.empty()

        non_ball_mask = detections.class_id != BALL_CLASS_ID
        people = detections[non_ball_mask]
        if len(people) == 0:
            return sv.Detections.empty()

        tracked = self._tracker.update_with_detections(people)
        return tracked


class BallKalmanTracker:
    """2D constant-velocity Kalman filter for pitch-space ball tracking & occlusion bridging.

    State vector: ``[x, y, vx, vy]^T`` in meters and meters/second.
    Rejects outlier false positives (white socks/logos) using a Euclidean/Mahalanobis gate
    and bridges brief occlusions up to ``ball_max_occlusion_frames``.
    """

    def __init__(self, config: KinematicsConfig, fps: float = 25.0) -> None:
        self.config = config
        self.dt = 1.0 / max(fps, 1.0)
        self.state: Optional[np.ndarray] = None  # (4,)
        self.P: Optional[np.ndarray] = None      # (4, 4)
        self.frames_since_detection: int = 0

        # Measurement & process noise
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.R = np.eye(2, dtype=np.float64) * 0.65
        self._build_transition(self.dt)

    def _build_transition(self, dt: float) -> None:
        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.96, 0.0],  # mild grass friction damping
                [0.0, 0.0, 0.0, 0.96],
            ],
            dtype=np.float64,
        )
        q_pos = 0.5 * (dt ** 2) * 8.0
        q_vel = dt * 8.0
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel]).astype(np.float64)

    def reset(self) -> None:
        self.state = None
        self.P = None
        self.frames_since_detection = 0

    def update(
        self,
        candidate_pitch_xy: np.ndarray,
        candidate_conf: Optional[np.ndarray] = None,
        candidate_pixel_xy: Optional[np.ndarray] = None,
    ) -> Optional[BallState]:
        """Advance Kalman filter by one frame and select the best gated ball measurement."""
        candidate_pitch_xy = (
            np.asarray(candidate_pitch_xy, dtype=np.float64).reshape(-1, 2)
            if len(candidate_pitch_xy) > 0
            else np.empty((0, 2), dtype=np.float64)
        )

        # 1. Predict step if already initialized
        if self.state is not None and self.P is not None:
            self.state = self.F @ self.state
            self.P = self.F @ self.P @ self.F.T + self.Q

        # 2. Pick best measurement (gated by distance to prediction when initialized)
        chosen_idx: Optional[int] = None
        if len(candidate_pitch_xy) > 0:
            if self.state is None:
                if candidate_conf is not None and len(candidate_conf) == len(candidate_pitch_xy):
                    chosen_idx = int(np.argmax(candidate_conf))
                else:
                    chosen_idx = 0
            else:
                pred_pos = self.state[:2]
                dists = np.linalg.norm(candidate_pitch_xy - pred_pos, axis=1)
                gate = self.config.ball_gate_distance_m * (1.0 + 0.15 * self.frames_since_detection)
                valid_idxs = np.where(dists <= gate)[0]
                if len(valid_idxs) > 0:
                    chosen_idx = int(valid_idxs[np.argmin(dists[valid_idxs])])
                elif self.frames_since_detection >= self.config.ball_max_occlusion_frames:
                    # Re-acquire after prolonged occlusion using highest confidence
                    if candidate_conf is not None and len(candidate_conf) == len(candidate_pitch_xy):
                        chosen_idx = int(np.argmax(candidate_conf))
                    else:
                        chosen_idx = int(np.argmin(dists))

        # 3. Update step or coast during brief occlusion
        chosen_px: Optional[tuple[float, float]] = None
        if chosen_idx is not None:
            z = candidate_pitch_xy[chosen_idx]
            if candidate_pixel_xy is not None and len(candidate_pixel_xy) > chosen_idx:
                chosen_px = (
                    float(candidate_pixel_xy[chosen_idx][0]),
                    float(candidate_pixel_xy[chosen_idx][1]),
                )
            if self.state is None:
                self.state = np.array([z[0], z[1], 0.0, 0.0], dtype=np.float64)
                self.P = np.diag([1.0, 1.0, 10.0, 10.0]).astype(np.float64)
            else:
                y = z - (self.H @ self.state)
                S = self.H @ self.P @ self.H.T + self.R
                K = self.P @ self.H.T @ np.linalg.inv(S)
                self.state = self.state + K @ y
                self.P = (np.eye(4) - K @ self.H) @ self.P
            self.frames_since_detection = 0
            return BallState(
                x=float(self.state[0]),
                y=float(self.state[1]),
                vx=float(self.state[2]),
                vy=float(self.state[3]),
                detected=True,
                frames_since_detection=0,
                pixel_xy=chosen_px,
            )

        # No measurement accepted
        if self.state is None:
            return None

        self.frames_since_detection += 1
        if self.frames_since_detection > self.config.ball_max_occlusion_frames:
            return None

        return BallState(
            x=float(self.state[0]),
            y=float(self.state[1]),
            vx=float(self.state[2]),
            vy=float(self.state[3]),
            detected=False,
            frames_since_detection=self.frames_since_detection,
            pixel_xy=None,
        )
