"""Realistic 22-player synthetic tactical buildup simulator with broadcast camera projection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import supervision as sv

from .detectors import (
    BALL_CLASS_ID,
    GOALKEEPER_CLASS_ID,
    PLAYER_CLASS_ID,
    REFEREE_CLASS_ID,
    FrameDetections,
)
from .homography import PitchHomographyEstimator
from .pitch_geometry import FifaPitchConfig


@dataclass
class SyntheticFrame:
    """Single simulated broadcast frame with ground-truth pitch state and detections."""

    frame_idx: int
    frame_bgr: np.ndarray
    detections: FrameDetections
    H_img_to_pitch_gt: np.ndarray
    H_pitch_to_img_gt: np.ndarray
    gt_player_positions: dict[int, tuple[float, float]]
    gt_ball_pos: tuple[float, float]


class TacticalScenarioSimulator:
    """Simulates a 12-second 11v11 attacking buildup with 3 passes & panning broadcast camera.

    Team 0 (Blue, attacks left -> right) builds from CB (#4) -> CM (#8) -> AM (#10)
    and plays a line-breaking through-ball to Striker (#9) making an off-ball run
    between Team 1's (Red) shifting 4-4-2 defensive block.
    """

    def __init__(
        self,
        pitch_config: FifaPitchConfig,
        fps: float = 25.0,
        duration_s: float = 10.0,
        frame_width: int = 960,
        frame_height: int = 540,
        seed: int = 42,
    ) -> None:
        self.pitch = pitch_config
        self.fps = fps
        self.num_frames = int(round(duration_s * fps))
        self.width = frame_width
        self.height = frame_height
        self.rng = np.random.default_rng(seed)
        self._init_rosters()

    def _init_rosters(self) -> None:
        # Team 0 (Blue, IDs 1..11, attacking left -> right)
        self.t0_base = {
            1: (6.0, 34.0),    # GK
            2: (28.0, 12.0),   # LB
            3: (24.0, 26.0),   # LCB
            4: (25.0, 42.0),   # RCB (starts with ball)
            5: (31.0, 56.0),   # RB
            6: (39.0, 30.0),   # DM
            7: (54.0, 10.0),   # LW
            8: (46.0, 44.0),   # CM (receives pass 1)
            9: (66.0, 31.0),   # ST (makes run for line-breaking pass 3)
            10: (58.0, 38.0),  # AM (receives pass 2, plays through-ball)
            11: (60.0, 56.0),  # RW
        }
        # Team 1 (Red, IDs 12..22, defending right goal, compact 4-4-2 block)
        self.t1_base = {
            12: (99.0, 34.0),  # GK
            13: (74.0, 18.0),  # RB
            14: (73.0, 29.0),  # RCB
            15: (73.0, 40.0),  # LCB
            16: (74.0, 51.0),  # LB
            17: (57.0, 18.0),  # RM
            18: (56.0, 31.0),  # RCM
            19: (56.0, 43.0),  # LCM
            20: (58.0, 54.0),  # LM
            21: (44.0, 28.0),  # ST1
            22: (45.0, 40.0),  # ST2
        }
        self.ref_base = {23: (48.0, 22.0)}

    def _player_state_at(self, t: float) -> tuple[dict[int, np.ndarray], dict[int, int], dict[int, int]]:
        """Return (positions, team_ids, class_ids) at time t [s]."""
        pos: dict[int, np.ndarray] = {}
        teams: dict[int, int] = {}
        classes: dict[int, int] = {}

        # Team 0 advances fluidly into attacking half
        for pid, (x0, y0) in self.t0_base.items():
            vx, vy = 1.4, 0.0
            if pid == 1:
                vx, vy = 0.25, 0.0
            elif pid == 4:
                vx, vy = 1.2, -0.3
            elif pid == 8:
                vx, vy = 2.0, -0.45
            elif pid == 10:
                vx, vy = 2.3, -0.35
            elif pid == 9:
                # Striker times a diagonal run in behind the defensive line
                vx = 3.2 if t > 4.0 else 1.8
                vy = -0.6 if t > 4.0 else 0.1
            elif pid == 7:
                vx, vy = 2.6, 0.35
            elif pid == 11:
                vx, vy = 2.4, -0.5

            x = np.clip(x0 + vx * t, 2.0, self.pitch.length - 3.0)
            y = np.clip(y0 + vy * t + 0.6 * np.sin(0.8 * t + pid), 3.0, self.pitch.width - 3.0)
            pos[pid] = np.array([x, y], dtype=np.float32)
            teams[pid] = 0
            classes[pid] = GOALKEEPER_CLASS_ID if pid == 1 else PLAYER_CLASS_ID

        # Team 1 shifts gradually deeper while trying to press the ball side
        for pid, (x0, y0) in self.t1_base.items():
            vx, vy = 1.0, 0.2
            if pid == 12:
                vx, vy = 0.1, 0.0
            elif pid in (14, 15):
                vx, vy = 1.2, 0.15
            elif pid in (18, 19):
                vx, vy = 1.1, -0.25
            x = np.clip(x0 + vx * t, 3.0, self.pitch.length - 2.0)
            y = np.clip(y0 + vy * t + 0.4 * np.cos(0.7 * t + pid), 4.0, self.pitch.width - 4.0)
            pos[pid] = np.array([x, y], dtype=np.float32)
            teams[pid] = 1
            classes[pid] = GOALKEEPER_CLASS_ID if pid == 12 else PLAYER_CLASS_ID

        # Referee
        rx = np.clip(self.ref_base[23][0] + 1.5 * t, 5.0, self.pitch.length - 5.0)
        ry = np.clip(self.ref_base[23][1] + 0.3 * np.sin(t), 5.0, self.pitch.width - 5.0)
        pos[23] = np.array([rx, ry], dtype=np.float32)
        teams[23] = -1
        classes[23] = REFEREE_CLASS_ID

        return pos, teams, classes

    def _ball_pos_at(self, t: float, pos: dict[int, np.ndarray]) -> np.ndarray:
        """Scripted realistic passing sequence: #4 -> #8 -> #10 -> #9 (line-breaking!)."""
        # Hold #4: [0.0, 1.4], Pass #4->#8: [1.4, 2.5]
        # Hold #8: [2.5, 4.0], Pass #8->#10: [4.0, 5.0]
        # Hold #10: [5.0, 6.4], Pass #10->#9: [6.4, 7.6]
        # Hold #9: [7.6, end]
        if t < 1.4:
            return pos[4] + np.array([0.6, 0.0], dtype=np.float32)
        if t < 2.5:
            a = (t - 1.4) / 1.1
            return (1.0 - a) * pos[4] + a * pos[8]
        if t < 4.0:
            return pos[8] + np.array([0.6, 0.0], dtype=np.float32)
        if t < 5.0:
            a = (t - 4.0) / 1.0
            return (1.0 - a) * pos[8] + a * pos[10]
        if t < 6.4:
            return pos[10] + np.array([0.7, 0.0], dtype=np.float32)
        if t < 7.6:
            a = (t - 6.4) / 1.2
            return (1.0 - a) * pos[10] + a * pos[9]
        return pos[9] + np.array([0.8, 0.0], dtype=np.float32)

    def _camera_homography(self, center_x_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Create a realistic broadcast perspective homography panning smoothly with the ball."""
        # Define a trapezoidal pitch window visible in the broadcast camera
        half_span = 34.0
        cx = float(np.clip(center_x_m, 28.0, self.pitch.length - 28.0))
        src_pitch = np.array(
            [
                [cx - half_span, 0.0],
                [cx + half_span, 0.0],
                [cx + half_span, self.pitch.width],
                [cx - half_span, self.pitch.width],
            ],
            dtype=np.float64,
        )
        # Perspective trapezoid in image pixels (far touchline narrower than near touchline)
        w, h = float(self.width), float(self.height)
        dst_img = np.array(
            [
                [0.14 * w, 0.14 * h],
                [0.86 * w, 0.14 * h],
                [0.98 * w, 0.90 * h],
                [0.02 * w, 0.90 * h],
            ],
            dtype=np.float64,
        )
        H_p2i, _ = cv2.findHomography(src_pitch, dst_img)
        H_i2p = np.linalg.inv(H_p2i)
        H_i2p /= H_i2p[2, 2]
        return H_i2p, H_p2i

    def _render_synthetic_broadcast(
        self,
        H_p2i: np.ndarray,
        pos: dict[int, np.ndarray],
        teams: dict[int, int],
        classes: dict[int, int],
        ball_xy: np.ndarray,
    ) -> tuple[np.ndarray, sv.Detections, np.ndarray, np.ndarray]:
        """Draw a synthetic broadcast frame and corresponding pixel detections/keypoints."""
        frame = np.full((self.height, self.width, 3), (30, 42, 34), dtype=np.uint8)

        # Draw grass pitch polygon + mowed stripes
        corners_m = np.array(
            [[0.0, 0.0], [self.pitch.length, 0.0], [self.pitch.length, self.pitch.width], [0.0, self.pitch.width]],
            dtype=np.float32,
        )
        corners_px = PitchHomographyEstimator.transform_points(corners_m, H_p2i)
        cv2.fillPoly(frame, [np.round(corners_px).astype(np.int32)], (46, 118, 52))

        for stripe_i in range(0, 14, 2):
            sx0 = stripe_i * (self.pitch.length / 14.0)
            sx1 = (stripe_i + 1) * (self.pitch.length / 14.0)
            poly_m = np.array([[sx0, 0.0], [sx1, 0.0], [sx1, self.pitch.width], [sx0, self.pitch.width]], dtype=np.float32)
            poly_px = PitchHomographyEstimator.transform_points(poly_m, H_p2i)
            cv2.fillPoly(frame, [np.round(poly_px).astype(np.int32)], (52, 130, 58))

        # Pitch markings
        verts_m = self.pitch.vertices
        verts_px = PitchHomographyEstimator.transform_points(verts_m, H_p2i)
        for i_s, i_e in self.pitch.edges:
            p1 = tuple(np.round(verts_px[i_s - 1]).astype(int))
            p2 = tuple(np.round(verts_px[i_e - 1]).astype(int))
            cv2.line(frame, p1, p2, (235, 240, 235), 2, cv2.LINE_AA)

        # Visible keypoints with slight realistic pixel noise (~0.6 px)
        kp_xy = np.zeros((32, 2), dtype=np.float32)
        kp_conf = np.zeros((32,), dtype=np.float32)
        for idx in range(32):
            px, py = float(verts_px[idx, 0]), float(verts_px[idx, 1])
            if 8.0 <= px <= self.width - 8.0 and 8.0 <= py <= self.height - 8.0:
                kp_xy[idx] = (
                    px + float(self.rng.normal(0.0, 0.5)),
                    py + float(self.rng.normal(0.0, 0.5)),
                )
                kp_conf[idx] = 0.94

        # Draw players (sorted back-to-front by y) and record bboxes
        xyxy_list, conf_list, cls_list = [], [], []
        for pid in sorted(pos.keys(), key=lambda k: pos[k][1]):
            pm = pos[pid]
            foot = PitchHomographyEstimator.transform_points(pm[None, :], H_p2i)[0]
            fx, fy = float(foot[0]), float(foot[1])
            if not (10.0 <= fx <= self.width - 10.0 and 35.0 <= fy <= self.height - 6.0):
                continue

            # Perspective-scaled player height (taller closer to bottom camera edge)
            depth_scale = 0.72 + 0.55 * (fy / self.height)
            bh = 44.0 * depth_scale
            bw = 18.0 * depth_scale
            x1, y1 = fx - bw / 2.0, fy - bh
            x2, y2 = fx + bw / 2.0, fy

            team_id = teams[pid]
            cls_id = classes[pid]
            if team_id == 0:
                jersey = (225, 115, 25)   # Blue jersey (BGR)
                shorts = (240, 240, 240)
            elif team_id == 1:
                jersey = (50, 55, 225)    # Red jersey (BGR)
                shorts = (35, 35, 45)
            else:
                jersey = (45, 215, 245)   # Yellow referee
                shorts = (25, 25, 25)

            if cls_id == GOALKEEPER_CLASS_ID:
                jersey = (180, 230, 80) if team_id == 0 else (200, 120, 220)

            # Draw torso + shorts + head so TorsoColorTeamClassifier actually classifies real pixels!
            cv2.rectangle(
                frame,
                (int(x1 + 0.15 * bw), int(y1 + 0.16 * bh)),
                (int(x2 - 0.15 * bw), int(y1 + 0.58 * bh)),
                jersey,
                -1,
            )
            cv2.rectangle(
                frame,
                (int(x1 + 0.20 * bw), int(y1 + 0.58 * bh)),
                (int(x2 - 0.20 * bw), int(y1 + 0.80 * bh)),
                shorts,
                -1,
            )
            cv2.circle(
                frame,
                (int(fx), int(y1 + 0.10 * bh)),
                max(int(0.18 * bw), 3),
                (170, 195, 220),
                -1,
            )

            xyxy_list.append([x1, y1, x2, y2])
            conf_list.append(0.92)
            cls_list.append(cls_id)

        # Draw ball
        bpx = PitchHomographyEstimator.transform_points(ball_xy[None, :], H_p2i)[0]
        bx, by = float(bpx[0]), float(bpx[1])
        if 6.0 <= bx <= self.width - 6.0 and 6.0 <= by <= self.height - 6.0:
            cv2.circle(frame, (int(bx), int(by)), 5, (250, 250, 250), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(bx), int(by)), 5, (20, 20, 20), 1, cv2.LINE_AA)
            xyxy_list.append([bx - 6.0, by - 6.0, bx + 6.0, by + 6.0])
            conf_list.append(0.88)
            cls_list.append(BALL_CLASS_ID)

        det = (
            sv.Detections(
                xyxy=np.asarray(xyxy_list, dtype=np.float32),
                confidence=np.asarray(conf_list, dtype=np.float32),
                class_id=np.asarray(cls_list, dtype=np.int32),
            )
            if xyxy_list
            else sv.Detections.empty()
        )
        return frame, det, kp_xy, kp_conf

    def generate_frames(self) -> list[SyntheticFrame]:
        """Generate the full sequence of synthetic broadcast frames & ground-truth metadata."""
        frames: list[SyntheticFrame] = []
        cam_x = 40.0
        for idx in range(self.num_frames):
            t = idx / self.fps
            pos, teams, classes = self._player_state_at(t)
            ball_xy = self._ball_pos_at(t, pos)
            # Smooth camera follow on ball
            cam_x = 0.90 * cam_x + 0.10 * float(ball_xy[0])
            H_i2p, H_p2i = self._camera_homography(cam_x)

            img, det, kp_xy, kp_conf = self._render_synthetic_broadcast(
                H_p2i, pos, teams, classes, ball_xy
            )
            frames.append(
                SyntheticFrame(
                    frame_idx=idx,
                    frame_bgr=img,
                    detections=FrameDetections(
                        detections=det,
                        keypoints_xy=kp_xy,
                        keypoints_conf=kp_conf,
                    ),
                    H_img_to_pitch_gt=H_i2p,
                    H_pitch_to_img_gt=H_p2i,
                    gt_player_positions={pid: (float(p[0]), float(p[1])) for pid, p in pos.items()},
                    gt_ball_pos=(float(ball_xy[0]), float(ball_xy[1])),
                )
            )
        return frames
