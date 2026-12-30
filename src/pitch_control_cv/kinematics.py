"""Metric pitch-coordinate kinematics and smoothed velocity estimation per player track."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import KinematicsConfig


@dataclass
class PlayerKinematics:
    """Metric state of a single tracked player/goalkeeper/referee on a frame."""

    tracker_id: int
    class_id: int
    team_id: int            # 0, 1, or -1 for referee
    x: float                # pitch x [m]
    y: float                # pitch y [m]
    vx: float               # velocity x [m/s]
    vy: float               # velocity y [m/s]
    speed: float            # speed [m/s]
    bbox_xyxy: tuple[float, float, float, float]
    foot_px: tuple[float, float]

    @property
    def pos(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float32)

    @property
    def vel(self) -> np.ndarray:
        return np.array([self.vx, self.vy], dtype=np.float32)


class KinematicsTracker:
    """Estimates smooth metric velocities (m/s) from tracked pitch coordinates."""

    def __init__(self, config: KinematicsConfig, fps: float = 25.0) -> None:
        self.config = config
        self.fps = max(fps, 1.0)
        self.dt = 1.0 / self.fps
        self._pos_history: dict[int, deque[tuple[int, float, float]]] = {}
        self._vel_ema: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        """Clear all velocity buffers (e.g., on a camera cut)."""
        self._pos_history.clear()
        self._vel_ema.clear()

    def update(
        self,
        frame_idx: int,
        tracker_ids: np.ndarray,
        class_ids: np.ndarray,
        team_ids: np.ndarray,
        pitch_xy: np.ndarray,
        bboxes_xyxy: np.ndarray,
        feet_px: np.ndarray,
    ) -> list[PlayerKinematics]:
        """Update track histories and return smoothed PlayerKinematics for all entities."""
        results: list[PlayerKinematics] = []
        max_len = max(self.config.velocity_window_frames, 3)

        for i in range(len(tracker_ids)):
            tid = int(tracker_ids[i])
            x = float(pitch_xy[i, 0])
            y = float(pitch_xy[i, 1])

            hist = self._pos_history.get(tid)
            if hist is None:
                hist = deque(maxlen=max_len)
                self._pos_history[tid] = hist
            elif len(hist) > 0 and (frame_idx - hist[-1][0]) > max_len:
                # Track disappeared for too long -> restart velocity cleanly
                hist.clear()
                self._vel_ema.pop(tid, None)

            hist.append((frame_idx, x, y))

            vx_raw, vy_raw = 0.0, 0.0
            if len(hist) >= 2:
                # Linear regression slope over the rolling window reduces homography jitter
                t_vals = np.array([h[0] * self.dt for h in hist], dtype=np.float64)
                x_vals = np.array([h[1] for h in hist], dtype=np.float64)
                y_vals = np.array([h[2] for h in hist], dtype=np.float64)
                t_centered = t_vals - t_vals.mean()
                denom = float(np.dot(t_centered, t_centered))
                if denom > 1e-8:
                    vx_raw = float(np.dot(t_centered, x_vals - x_vals.mean()) / denom)
                    vy_raw = float(np.dot(t_centered, y_vals - y_vals.mean()) / denom)

            raw_vel = np.array([vx_raw, vy_raw], dtype=np.float64)
            # Clamp unphysical velocity spikes caused by bbox or keypoint jitter
            raw_speed = float(np.linalg.norm(raw_vel))
            if raw_speed > self.config.max_player_speed_mps:
                raw_vel *= self.config.max_player_speed_mps / raw_speed

            if tid in self._vel_ema:
                alpha = self.config.velocity_ema_alpha
                smooth_vel = (1.0 - alpha) * self._vel_ema[tid] + alpha * raw_vel
            else:
                smooth_vel = raw_vel
            self._vel_ema[tid] = smooth_vel

            speed = float(np.linalg.norm(smooth_vel))
            bbox = tuple(float(v) for v in bboxes_xyxy[i])
            foot = (float(feet_px[i, 0]), float(feet_px[i, 1]))
            results.append(
                PlayerKinematics(
                    tracker_id=tid,
                    class_id=int(class_ids[i]),
                    team_id=int(team_ids[i]),
                    x=x,
                    y=y,
                    vx=float(smooth_vel[0]),
                    vy=float(smooth_vel[1]),
                    speed=speed,
                    bbox_xyxy=bbox,  # type: ignore[arg-type]
                    foot_px=foot,
                )
            )
        return results
