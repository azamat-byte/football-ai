"""Broadcast overlay, 2D Spearman Pitch Control radar, and freeze-frame visual renderer."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import queue
import shutil
import subprocess
import threading
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon
import numpy as np

from .config import RenderConfig
from .detectors import GOALKEEPER_CLASS_ID, REFEREE_CLASS_ID
from .homography import HomographyResult, PitchHomographyEstimator
from .kinematics import PlayerKinematics
from .passing_lanes import PassOption
from .pitch_control import PitchControlSurface
from .pitch_geometry import FifaPitchConfig
from .possession_events import PassEvent, PossessionState
from .tracker import BallState


def _risk_color_bgr(risk: float) -> tuple[int, int, int]:
    """Color-code passing lanes: emerald green (open), amber (contested), crimson (blocked)."""
    if risk < 0.25:
        return (110, 225, 95)    # Green (BGR)
    if risk < 0.55:
        return (55, 195, 250)    # Amber (BGR)
    return (80, 85, 240)         # Red (BGR)


def _risk_color_hex(risk: float) -> str:
    if risk < 0.25:
        return "#4ADE80"
    if risk < 0.55:
        return "#FBBF24"
    return "#F87171"


class TacticalRenderer:
    """Renders broadcast overlays + 2D Pitch Control tactical radar composite frames."""

    def __init__(self, pitch_config: FifaPitchConfig, render_config: RenderConfig) -> None:
        self.pitch_config = pitch_config
        self.render_config = render_config
        self._ball_trail: deque[tuple[float, float]] = deque(maxlen=35)
        self._pc_history: deque[float] = deque(maxlen=150)
        self._cached_pc_id: Optional[int] = None
        self._cached_radar_bg: Optional[np.ndarray] = None
        self._empty_radar_bg: np.ndarray = self._build_radar_bg(None)

    def reset_trails(self) -> None:
        self._ball_trail.clear()
        self._cached_pc_id = None
        self._cached_radar_bg = None

    def _pitch_to_radar(self, x_m: float, y_m: float, pad: int = 24) -> tuple[int, int]:
        rw = self.render_config.radar_width
        rh = self.render_config.radar_height
        px = int(pad + (x_m / self.pitch_config.length) * (rw - 2 * pad))
        py = int(pad + (y_m / self.pitch_config.width) * (rh - 2 * pad))
        return px, py

    def _build_radar_bg(self, pitch_control: Optional[PitchControlSurface], pad: int = 24) -> np.ndarray:
        """Render the Pitch Control heatmap + FIFA pitch lines (cached across interpolated frames!)."""
        rw = self.render_config.radar_width
        rh = self.render_config.radar_height
        canvas = np.full((rh, rw, 3), (24, 28, 36), dtype=np.uint8)

        x0, y0 = pad, pad
        x1, y1 = rw - pad, rh - pad
        pw, ph = x1 - x0, y1 - y0
        cv2.rectangle(canvas, (x0, y0), (x1, y1), (34, 48, 42), thickness=-1)

        if pitch_control is not None:
            p0 = pitch_control.ppcf_team0
            p0_up = cv2.resize(p0, (pw, ph), interpolation=cv2.INTER_LINEAR)
            p0_up = np.clip(p0_up, 0.0, 1.0)

            c0 = np.array(self.render_config.team_0_color_bgr, dtype=np.float32)
            c1 = np.array(self.render_config.team_1_color_bgr, dtype=np.float32)
            mid = np.array([34.0, 44.0, 42.0], dtype=np.float32)

            t0_strength = np.clip((p0_up - 0.5) * 2.0, 0.0, 1.0)[..., None]
            t1_strength = np.clip((0.5 - p0_up) * 2.0, 0.0, 1.0)[..., None]
            heat = mid * (1.0 - t0_strength - t1_strength) + c0 * t0_strength + c1 * t1_strength

            roi = canvas[y0:y1, x0:x1].astype(np.float32)
            if (
                self.render_config.show_fov_mask
                and pitch_control.fov_polygon_m is not None
                and len(pitch_control.fov_polygon_m) >= 3
            ):
                fov_pts = np.array(
                    [self._pitch_to_radar(float(pt[0]), float(pt[1]), pad) for pt in pitch_control.fov_polygon_m],
                    dtype=np.int32,
                )
                fov_mask_roi = np.zeros((ph, pw), dtype=np.float32)
                cv2.fillPoly(fov_mask_roi, [fov_pts - np.array([x0, y0], dtype=np.int32)], 1.0)
                alpha_map = (0.14 + 0.48 * fov_mask_roi)[..., None]
                blended = (1.0 - alpha_map) * roi + alpha_map * heat
                canvas[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
                cv2.polylines(canvas, [fov_pts], True, (220, 232, 245), 1, cv2.LINE_AA)
            else:
                blended = 0.42 * roi + 0.58 * heat
                canvas[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

        # Crisp FIFA pitch markings baked into the cached radar background
        line_col = (210, 220, 228)
        verts = self.pitch_config.vertices
        for i_start, i_end in self.pitch_config.edges:
            a = self._pitch_to_radar(float(verts[i_start - 1, 0]), float(verts[i_start - 1, 1]), pad)
            b = self._pitch_to_radar(float(verts[i_end - 1, 0]), float(verts[i_end - 1, 1]), pad)
            cv2.line(canvas, a, b, line_col, 1, cv2.LINE_AA)

        cc = self._pitch_to_radar(self.pitch_config.length / 2.0, self.pitch_config.width / 2.0, pad)
        r_px = int((self.pitch_config.centre_circle_radius / self.pitch_config.length) * pw)
        cv2.circle(canvas, cc, r_px, line_col, 1, cv2.LINE_AA)
        cv2.circle(canvas, cc, 2, line_col, -1, cv2.LINE_AA)
        for spot_x in (self.pitch_config.penalty_spot_distance, self.pitch_config.length - self.pitch_config.penalty_spot_distance):
            sp = self._pitch_to_radar(spot_x, self.pitch_config.width / 2.0, pad)
            cv2.circle(canvas, sp, 2, line_col, -1, cv2.LINE_AA)
        return canvas

    def draw_2d_radar(
        self,
        players: list[PlayerKinematics],
        ball: Optional[BallState],
        pitch_control: Optional[PitchControlSurface],
        pass_options: list[PassOption],
        possession: PossessionState,
    ) -> np.ndarray:
        """Render the 2D dark-slate FIFA pitch with cached Pitch Control background."""
        pad = 24
        if pitch_control is None:
            canvas = self._empty_radar_bg.copy()
        else:
            pc_id = id(pitch_control)
            if pc_id != self._cached_pc_id or self._cached_radar_bg is None:
                self._cached_radar_bg = self._build_radar_bg(pitch_control, pad=pad)
                self._cached_pc_id = pc_id
            canvas = self._cached_radar_bg.copy()

        # 3. Ball trail
        if self.render_config.show_ball_trail and len(self._ball_trail) >= 2:
            pts_trail = [self._pitch_to_radar(bx, by, pad) for bx, by in self._ball_trail]
            for i in range(1, len(pts_trail)):
                alpha = i / len(pts_trail)
                col = (int(100 + 155 * alpha), int(180 + 75 * alpha), 255)
                cv2.line(canvas, pts_trail[i - 1], pts_trail[i], col, 2, cv2.LINE_AA)

        # 4. Top-K passing lanes
        if self.render_config.show_passing_lanes and pass_options:
            for opt in reversed(pass_options[:3]):
                p_from = self._pitch_to_radar(opt.passer_xy[0], opt.passer_xy[1], pad)
                p_to = self._pitch_to_radar(opt.receiver_xy[0], opt.receiver_xy[1], pad)
                col = _risk_color_bgr(opt.interception_risk)
                thick = 3 if opt.rank == 1 else 2
                cv2.arrowedLine(canvas, p_from, p_to, col, thick, cv2.LINE_AA, tipLength=0.08)

                # Compact risk badge at midpoint
                mx = (p_from[0] + p_to[0]) // 2
                my = (p_from[1] + p_to[1]) // 2
                tag = f"#{opt.rank} {int(round(opt.completion_prob * 100))}%"
                if opt.is_line_breaking:
                    tag += " LB"
                cv2.rectangle(canvas, (mx - 24, my - 9), (mx + 34, my + 6), (18, 22, 30), -1)
                cv2.putText(
                    canvas,
                    tag,
                    (mx - 22, my + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    col,
                    1,
                    cv2.LINE_AA,
                )

        # 5. Players & velocity vectors
        for p in players:
            if not self.pitch_config.is_inside(p.pos, margin=4.0)[0]:
                continue
            pt = self._pitch_to_radar(p.x, p.y, pad)
            if p.team_id == 0:
                col = self.render_config.team_0_color_bgr
            elif p.team_id == 1:
                col = self.render_config.team_1_color_bgr
            else:
                col = self.render_config.referee_color_bgr

            # Velocity arrow (0.6s lookahead)
            if self.render_config.show_velocity_arrows and p.speed > 0.6 and p.team_id in (0, 1):
                end_pt = self._pitch_to_radar(p.x + p.vx * 0.65, p.y + p.vy * 0.65, pad)
                cv2.arrowedLine(canvas, pt, end_pt, (230, 235, 240), 1, cv2.LINE_AA, tipLength=0.3)

            rad = 7 if p.tracker_id == possession.carrier_id else 6
            border = (255, 255, 255) if p.tracker_id == possession.carrier_id else (18, 20, 26)
            cv2.circle(canvas, pt, rad + 1, border, -1, cv2.LINE_AA)
            cv2.circle(canvas, pt, rad - 1, col, -1, cv2.LINE_AA)
            if p.class_id == GOALKEEPER_CLASS_ID:
                cv2.circle(canvas, pt, rad + 2, (255, 220, 90), 1, cv2.LINE_AA)

            cv2.putText(
                canvas,
                str(p.tracker_id),
                (pt[0] - 5, pt[1] + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.28,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # 6. Ball marker
        if ball is not None:
            bpt = self._pitch_to_radar(ball.x, ball.y, pad)
            cv2.circle(canvas, bpt, 5, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(canvas, bpt, 4, (255, 255, 255), -1, cv2.LINE_AA)

        return canvas

    def annotate_broadcast(
        self,
        frame_bgr: np.ndarray,
        players: list[PlayerKinematics],
        ball: Optional[BallState],
        homography: HomographyResult,
        pass_options: list[PassOption],
        possession: PossessionState,
        target_height: Optional[int] = None,
    ) -> np.ndarray:
        """Draw team ellipses, perspective-projected passing lanes, and ball marker on broadcast.

        When ``target_height`` is smaller than the input height, resizes the frame FIRST before
        drawing overlays (~3x fewer pixels to blend and copy!).
        """
        orig_h, orig_w = frame_bgr.shape[:2]
        if target_height is not None and orig_h > target_height:
            scale = float(target_height) / float(orig_h)
            new_w = max(2, int(round(orig_w * scale)) // 2 * 2)
            new_h = max(2, int(target_height) // 2 * 2)
            out = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            sx = new_w / float(orig_w)
            sy = new_h / float(orig_h)
        else:
            out = frame_bgr.copy()
            sx, sy = 1.0, 1.0

        h_img, w_img = out.shape[:2]
        S_mat = np.diag([sx, sy, 1.0]) if (sx != 1.0 or sy != 1.0) else None
        H_p2i = (
            (S_mat @ homography.H_pitch_to_img)
            if (S_mat is not None and homography.H_pitch_to_img is not None)
            else homography.H_pitch_to_img
        )

        # Optional inverse-projected pitch wireframe for visual calibration check
        if self.render_config.show_pitch_grid and homography.is_valid and H_p2i is not None:
            verts_px = PitchHomographyEstimator.transform_points(
                self.pitch_config.vertices, H_p2i
            )
            for i_start, i_end in self.pitch_config.edges:
                a = tuple(np.round(verts_px[i_start - 1]).astype(int))
                b = tuple(np.round(verts_px[i_end - 1]).astype(int))
                if -w_img < a[0] < 2 * w_img and -w_img < b[0] < 2 * w_img:
                    cv2.line(out, a, b, (120, 220, 180), 1, cv2.LINE_AA)

        # Perspective-projected top-K passing lanes drawn directly on grass (avoids full-frame copy+blend!)
        if (
            self.render_config.show_passing_lanes
            and homography.is_valid
            and H_p2i is not None
            and pass_options
        ):
            for opt in reversed(pass_options[:3]):
                pts_m = np.array([opt.passer_xy, opt.receiver_xy], dtype=np.float32)
                pts_px = PitchHomographyEstimator.transform_points(pts_m, H_p2i)
                p1 = tuple(np.round(pts_px[0]).astype(int))
                p2 = tuple(np.round(pts_px[1]).astype(int))
                if (
                    -200 <= p1[0] <= w_img + 200
                    and -200 <= p1[1] <= h_img + 200
                    and -200 <= p2[0] <= w_img + 200
                    and -200 <= p2[1] <= h_img + 200
                ):
                    col = _risk_color_bgr(opt.interception_risk)
                    thick = max(2, int(round((3 if opt.rank == 1 else 2) * sy)))
                    cv2.arrowedLine(out, p1, p2, col, thick, cv2.LINE_AA, tipLength=0.06)

        # Player ground ellipses & track IDs
        for p in players:
            x1, y1, x2, y2 = p.bbox_xyxy
            bw = max(int(round((x2 - x1) * sx)), 8)
            cx, cy = int(round(p.foot_px[0] * sx)), int(round(p.foot_px[1] * sy))
            if p.team_id == 0:
                col = self.render_config.team_0_color_bgr
            elif p.team_id == 1:
                col = self.render_config.team_1_color_bgr
            else:
                col = self.render_config.referee_color_bgr

            is_carrier = p.tracker_id == possession.carrier_id
            cv2.ellipse(
                out,
                (cx, cy),
                (max(bw // 2, 8), max(int(bw * 0.22), 4)),
                0.0,
                -45.0,
                235.0,
                (255, 255, 255) if is_carrier else col,
                3 if is_carrier else 2,
                cv2.LINE_AA,
            )
            label = f"#{p.tracker_id}"
            cv2.rectangle(out, (cx - 15, cy + 4), (cx + 15, cy + 18), col, -1)
            cv2.putText(
                out,
                label,
                (cx - 12, cy + 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        # Ball pointer triangle
        if ball is not None:
            bpx = (ball.pixel_xy[0] * sx, ball.pixel_xy[1] * sy) if ball.pixel_xy is not None else None
            if bpx is None and homography.is_valid and H_p2i is not None:
                proj = PitchHomographyEstimator.transform_points(
                    ball.pos[None, :], H_p2i
                )[0]
                bpx = (float(proj[0]), float(proj[1]))
            if bpx is not None:
                bx, by = int(round(bpx[0])), int(round(bpx[1]))
                if 0 <= bx < w_img and 0 <= by < h_img:
                    tri = np.array([[bx, by - 6], [bx - 7, by - 18], [bx + 7, by - 18]], dtype=np.int32)
                    cv2.fillPoly(out, [tri], (40, 235, 255))
                    cv2.polylines(out, [tri], True, (20, 20, 20), 1, cv2.LINE_AA)

        return out

    def render_composite(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        players: list[PlayerKinematics],
        ball: Optional[BallState],
        homography: HomographyResult,
        pitch_control: Optional[PitchControlSurface],
        pass_options: list[PassOption],
        possession: PossessionState,
        recent_event: Optional[PassEvent] = None,
    ) -> np.ndarray:
        """Compose broadcast video + 2D Pitch Control tactical radar + dark HUD panel."""
        if ball is not None:
            self._ball_trail.append((ball.x, ball.y))
        if pitch_control is not None:
            self._pc_history.append(pitch_control.team0_control_pct)

        # Pre-resize broadcast BEFORE drawing overlays when video_max_height is configured (~3x faster!)
        min_panel_h = self.render_config.radar_height + 220
        target_h = (
            max(int(self.render_config.video_max_height), min_panel_h) // 2 * 2
            if self.render_config.video_max_height is not None
            else None
        )

        annotated = self.annotate_broadcast(
            frame_bgr, players, ball, homography, pass_options, possession,
            target_height=target_h,
        )
        radar = self.draw_2d_radar(
            players, ball, pitch_control, pass_options, possession
        )

        # Build right-side tactical dashboard column (radar + live HUD + PC sparkline)
        bh, bw = annotated.shape[:2]
        rw = self.render_config.radar_width
        panel_h = max(bh, min_panel_h)
        if bh != panel_h:
            scale = panel_h / bh
            annotated = cv2.resize(annotated, (max(2, int(bw * scale) // 2 * 2), panel_h), interpolation=cv2.INTER_LINEAR)
            bh, bw = annotated.shape[:2]

        sidebar = np.full((panel_h, rw, 3), (18, 22, 30), dtype=np.uint8)
        sidebar[: radar.shape[0], : rw] = radar

        # HUD text section below radar
        y_cur = radar.shape[0] + 24
        cv2.putText(
            sidebar,
            f"FRAME {frame_idx:04d}  |  PURE-PHYSICS TACTICAL ENGINE",
            (18, y_cur),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (175, 190, 210),
            1,
            cv2.LINE_AA,
        )
        y_cur += 26

        if pitch_control is not None:
            t0_pc = pitch_control.team0_control_pct
            t1_pc = pitch_control.team1_control_pct
            bar_x, bar_w, bar_h = 18, rw - 36, 16
            split = int(bar_w * (t0_pc / 100.0))
            cv2.rectangle(sidebar, (bar_x, y_cur), (bar_x + split, y_cur + bar_h), self.render_config.team_0_color_bgr, -1)
            cv2.rectangle(sidebar, (bar_x + split, y_cur), (bar_x + bar_w, y_cur + bar_h), self.render_config.team_1_color_bgr, -1)
            y_cur += 32
            fov_lbl = " (FOV)" if pitch_control.fov_mask is not None else ""
            cv2.putText(
                sidebar,
                f"Pitch Control{fov_lbl}:  Team A {t0_pc:4.1f}%  vs  Team B {t1_pc:4.1f}%",
                (18, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            y_cur += 22
            cv2.putText(
                sidebar,
                f"Att. Third PC:  Team A {pitch_control.team0_att_third_pct:4.1f}%  |  Team B {pitch_control.team1_att_third_pct:4.1f}%",
                (18, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (170, 185, 200),
                1,
                cv2.LINE_AA,
            )
            y_cur += 26

        if possession.carrier_id is not None:
            team_lbl = "Team A" if possession.team_id == 0 else "Team B"
            cv2.putText(
                sidebar,
                f"Ball Carrier: #{possession.carrier_id} ({team_lbl})",
                (18, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (120, 235, 160),
                1,
                cv2.LINE_AA,
            )
            y_cur += 22
            if pass_options:
                best = pass_options[0]
                lb_tag = " [LINE-BREAKING]" if best.is_line_breaking else ""
                cv2.putText(
                    sidebar,
                    f"Best Option: -> #{best.receiver_id} | Open {best.completion_prob*100:.0f}% | Byp {best.opponents_bypassed}{lb_tag}",
                    (18, y_cur),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.41,
                    _risk_color_bgr(best.interception_risk),
                    1,
                    cv2.LINE_AA,
                )
                y_cur += 22
        else:
            status = "Ball in flight" if possession.in_flight else "No confirmed carrier"
            cv2.putText(
                sidebar,
                f"Possession: {status}",
                (18, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (185, 195, 210),
                1,
                cv2.LINE_AA,
            )
            y_cur += 22

        if recent_event is not None:
            ev_col = (110, 230, 120) if recent_event.outcome == "completed" else (85, 95, 240)
            cv2.putText(
                sidebar,
                f"Last Pass: #{recent_event.passer_id}->#{recent_event.receiver_id} ({recent_event.outcome}, {recent_event.actual_distance_m:.1f}m)",
                (18, y_cur),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                ev_col,
                1,
                cv2.LINE_AA,
            )
            y_cur += 22

        if len(self._pc_history) >= 2 and y_cur + 55 < panel_h:
            sx0, sx1 = 18, rw - 18
            sy0, sy1 = panel_h - 62, panel_h - 16
            cv2.rectangle(sidebar, (sx0, sy0), (sx1, sy1), (28, 34, 46), -1)
            mid_y = (sy0 + sy1) // 2
            cv2.line(sidebar, (sx0, mid_y), (sx1, mid_y), (70, 80, 95), 1)
            vals = list(self._pc_history)
            pts = []
            for idx, v in enumerate(vals):
                px = int(sx0 + (idx / max(len(vals) - 1, 1)) * (sx1 - sx0))
                py = int(sy1 - (np.clip(v, 0.0, 100.0) / 100.0) * (sy1 - sy0))
                pts.append((px, py))
            for i in range(1, len(pts)):
                cv2.line(sidebar, pts[i - 1], pts[i], self.render_config.team_0_color_bgr, 2, cv2.LINE_AA)

        composite = np.hstack([annotated, sidebar])
        # Final clamp if video_max_height < min_panel_h (e.g., 480p in tests)
        max_h = self.render_config.video_max_height
        if max_h is not None and composite.shape[0] > max_h:
            scale = max_h / composite.shape[0]
            new_w = max(2, int(round(composite.shape[1] * scale)) // 2 * 2)
            new_h = max(2, int(max_h) // 2 * 2)
            composite = cv2.resize(composite, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        return composite


class AsyncVideoWriter:
    """Background-threaded H.264 video writer (ffmpeg NVENC/libx264 pipe or OpenCV fallback).

    Encodes frames asynchronously on a worker thread so video writing overlaps 100% with
    GPU inference and physics, producing instant web-ready H.264 with zero post-pass wait.
    """

    def __init__(
        self,
        output_path: Path,
        fps: float,
        width: int,
        height: int,
        use_h264: bool = True,
        queue_size: int = 48,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width) // 2 * 2
        self.height = int(height) // 2 * 2
        self.fps = float(fps)
        self._queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=queue_size)
        self._proc: Optional[subprocess.Popen] = None
        self._cv_writer: Optional[cv2.VideoWriter] = None

        ffmpeg = shutil.which("ffmpeg") if use_h264 else None
        self.codec_name = "mp4v"
        if ffmpeg is not None:
            codec_args = self._select_ffmpeg_codec(ffmpeg)
            self.codec_name = codec_args[1]
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{self.fps:.3f}",
                "-i",
                "-",
                *codec_args,
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        else:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, self.fps, (self.width, self.height)
            )

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @staticmethod
    def _select_ffmpeg_codec(ffmpeg: str) -> list[str]:
        try:
            probe = subprocess.run(
                [ffmpeg, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                check=False,
                timeout=3,
            )
            if "h264_nvenc" in probe.stdout:
                test = subprocess.run(
                    [
                        ffmpeg, "-y", "-loglevel", "error",
                        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.04",
                        "-c:v", "h264_nvenc", "-f", "null", "-",
                    ],
                    capture_output=True,
                    check=False,
                    timeout=5,
                )
                if test.returncode == 0:
                    return ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "27"]
        except Exception:
            pass
        return ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "26"]

    def _worker(self) -> None:
        while True:
            frame = self._queue.get()
            if frame is None:
                self._queue.task_done()
                break
            try:
                if frame.shape[1] != self.width or frame.shape[0] != self.height:
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                if self._proc is not None and self._proc.stdin is not None:
                    self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                elif self._cv_writer is not None:
                    self._cv_writer.write(frame)
            except BrokenPipeError:
                pass
            finally:
                self._queue.task_done()

    def write(self, frame: np.ndarray) -> None:
        self._queue.put(frame)

    def release(self) -> None:
        self._queue.put(None)
        self._thread.join()
        if self._proc is not None:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except Exception:
                    pass
            self._proc.wait()
        if self._cv_writer is not None:
            self._cv_writer.release()


def add_highlight_banner(frame_bgr: np.ndarray, text: str) -> np.ndarray:
    """Stamp a sleek top tactical banner onto highlight-reel frames."""
    out = frame_bgr.copy()
    h, w = out.shape[:2]
    bar_h = max(32, int(h * 0.055))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.82, out, 0.18, 0.0, out)
    cv2.rectangle(out, (0, bar_h - 2), (w, bar_h), (56, 189, 248), -1)
    cv2.putText(
        out,
        text,
        (16, int(bar_h * 0.68)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.48, h / 1150.0),
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )
    return out


def transcode_to_h264(video_path: Path) -> Path:
    """Re-encode an OpenCV mp4v video to compact web-playable H.264 if ffmpeg is installed."""
    if not video_path.exists() or shutil.which("ffmpeg") is None:
        return video_path
    tmp_out = video_path.with_name(f"{video_path.stem}_h264.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-crf",
        "24",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    try:
        res = subprocess.run(cmd, check=False, capture_output=True)
        if res.returncode == 0 and tmp_out.exists() and tmp_out.stat().st_size > 0:
            tmp_out.replace(video_path)
        else:
            tmp_out.unlink(missing_ok=True)
    except Exception:
        tmp_out.unlink(missing_ok=True)
    return video_path


def extract_highlights_from_video(
    source_video: Path,
    output_path: Path,
    intervals_s: list[tuple[float, float]],
    fps: float = 25.0,
) -> Optional[Path]:
    """Build highlights.mp4 quickly AFTER annotated.mp4 closes (avoids dual competing encoders).

    Merges overlapping intervals and uses a single fast ffmpeg filter_complex trim+concat pass
    (falling back to OpenCV frame copy if ffmpeg is unavailable).
    """
    if not source_video.exists() or not intervals_s:
        return None

    # Merge overlapping or adjacent (<0.6s gap) highlight intervals
    sorted_iv = sorted((max(0.0, s), max(s + 0.5, e)) for s, e in intervals_s)
    merged: list[tuple[float, float]] = [sorted_iv[0]]
    for s, e in sorted_iv[1:]:
        ps, pe = merged[-1]
        if s <= pe + 0.6:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        parts = []
        concat_inputs = []
        for idx, (s, e) in enumerate(merged):
            parts.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{idx}]")
            concat_inputs.append(f"[v{idx}]")
        flt = ";".join(parts) + f";{''.join(concat_inputs)}concat=n={len(merged)}:v=1:a=0[vout]"
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(source_video),
            "-filter_complex", flt,
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(output_path),
        ]
        res = subprocess.run(cmd, check=False, capture_output=True)
        if res.returncode == 0 and output_path.exists() and output_path.stat().st_size > 0:
            return output_path

    # OpenCV fallback if ffmpeg is unavailable
    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        return None
    v_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), v_fps, (w, h))
    written = 0
    try:
        for s, e in merged:
            f0 = max(0, int(round(s * v_fps)))
            f1 = max(f0 + 1, int(round(e * v_fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            for _ in range(f1 - f0):
                ok, frame = cap.read()
                if not ok:
                    break
                wr.write(frame)
                written += 1
    finally:
        wr.release()
        cap.release()
    return output_path if written > 0 else None


def save_freeze_frame_figure(
    output_path: Path,
    pitch_config: FifaPitchConfig,
    players: list[PlayerKinematics],
    ball: Optional[BallState],
    pitch_control: Optional[PitchControlSurface],
    pass_options: list[PassOption],
    title: str = "Tactical Freeze-Frame: Spearman Pitch Control & Passing Lanes",
    actual_receiver_id: Optional[int] = None,
    dpi: int = 120,
) -> Path:
    """Save a publication-grade dark-slate matplotlib figure of a tactical moment."""
    fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=dpi)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#16231F")

    L, W = pitch_config.length, pitch_config.width

    # 1. Pitch Control contour/heatmap (dimmed outside visible broadcast FOV when available)
    if pitch_control is not None:
        if pitch_control.fov_mask is not None:
            alpha_arr = np.where(pitch_control.fov_mask, 0.62, 0.14).astype(np.float32)
            ax.imshow(
                pitch_control.ppcf_team0,
                extent=(0.0, L, W, 0.0),
                origin="upper",
                cmap="coolwarm_r",
                vmin=0.0,
                vmax=1.0,
                alpha=alpha_arr,
                interpolation="bicubic",
                zorder=1,
            )
            if pitch_control.fov_polygon_m is not None and len(pitch_control.fov_polygon_m) >= 3:
                ax.add_patch(
                    Polygon(
                        pitch_control.fov_polygon_m,
                        closed=True,
                        fill=False,
                        edgecolor="#E2E8F0",
                        lw=1.3,
                        ls="--",
                        alpha=0.75,
                        zorder=2,
                    )
                )
        else:
            ax.imshow(
                pitch_control.ppcf_team0,
                extent=(0.0, L, W, 0.0),
                origin="upper",
                cmap="coolwarm_r",
                vmin=0.0,
                vmax=1.0,
                alpha=0.58,
                interpolation="bicubic",
                zorder=1,
            )

    # 2. FIFA Pitch lines
    verts = pitch_config.vertices
    for i_start, i_end in pitch_config.edges:
        p1, p2 = verts[i_start - 1], verts[i_end - 1]
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#E2E8F0", lw=1.3, alpha=0.85, zorder=2)

    cc = Circle((L / 2.0, W / 2.0), pitch_config.centre_circle_radius, fill=False, edgecolor="#E2E8F0", lw=1.3, alpha=0.85, zorder=2)
    ax.add_patch(cc)
    ax.scatter([L / 2.0, pitch_config.penalty_spot_distance, L - pitch_config.penalty_spot_distance], [W / 2.0] * 3, c="#E2E8F0", s=16, zorder=2)

    # 3. Top-4 passing lanes
    for opt in reversed(pass_options[:4]):
        col = _risk_color_hex(opt.interception_risk)
        is_actual = actual_receiver_id is not None and opt.receiver_id == actual_receiver_id
        lw = 3.0 if (opt.rank == 1 or is_actual) else 1.8
        ls = "-" if opt.rank == 1 else "--"
        ax.annotate(
            "",
            xy=opt.receiver_xy,
            xytext=opt.passer_xy,
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=col, lw=lw, ls=ls),
            zorder=4,
        )
        mx = 0.5 * (opt.passer_xy[0] + opt.receiver_xy[0])
        my = 0.5 * (opt.passer_xy[1] + opt.receiver_xy[1])
        tag = f"#{opt.rank} {opt.completion_prob*100:.0f}%"
        if opt.is_line_breaking:
            tag += " LB"
        if is_actual:
            tag += " ★"
        ax.text(
            mx, my, tag,
            color="#F8FAFC", fontsize=8, fontweight="bold",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#0F172A", edgecolor=col, alpha=0.88),
            zorder=6,
        )

    # 4. Players & velocities
    for p in players:
        if not pitch_config.is_inside(p.pos, margin=3.0)[0]:
            continue
        col = "#38BDF8" if p.team_id == 0 else ("#F87171" if p.team_id == 1 else "#FACC15")
        if p.speed > 0.5 and p.team_id in (0, 1):
            ax.arrow(
                p.x, p.y, p.vx * 0.65, p.vy * 0.65,
                head_width=0.75, head_length=0.95, fc="#E2E8F0", ec="#E2E8F0", alpha=0.75, zorder=4,
            )
        ax.scatter([p.x], [p.y], s=190, c=col, edgecolors="#F8FAFC", linewidths=1.5, zorder=5)
        ax.text(p.x, p.y, str(p.tracker_id), color="#0F172A", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)

    # 5. Ball
    if ball is not None:
        ax.scatter([ball.x], [ball.y], s=85, c="#FFFFFF", edgecolors="#0F172A", linewidths=1.6, zorder=7)

    ax.set_xlim(-2.5, L + 2.5)
    ax.set_ylim(W + 2.5, -2.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, color="#F8FAFC", fontsize=12.5, fontweight="bold", pad=12)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_match_summary_report(
    output_path: Path,
    frames_df,
    events_df,
    title: str = "Full-Match Tactical Report — Spearman Pitch Control & Passing Lanes",
) -> Path:
    """Save a 3-panel dark-slate match tactical summary dashboard (PNG)."""
    fig = plt.figure(figsize=(13.5, 7.8), dpi=150)
    fig.patch.set_facecolor("#0F172A")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.35, wspace=0.25)

    ax_tl = fig.add_subplot(gs[0, :])
    ax_bar = fig.add_subplot(gs[1, 0])
    ax_pass = fig.add_subplot(gs[1, 1])

    for ax in (ax_tl, ax_bar, ax_pass):
        ax.set_facecolor("#1E293B")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.tick_params(colors="#CBD5E1", labelsize=9)

    # Panel 1: Rolling Pitch Control Timeline over Match Minutes
    valid = frames_df[frames_df["homography_valid"].astype(bool)].copy() if len(frames_df) else frames_df
    if len(valid) > 0 and valid["team0_pc_pct"].notna().any():
        mins = valid["timestamp_s"].to_numpy(dtype=float) / 60.0
        win = max(5, min(75, len(valid) // 25))
        pc_smooth = valid["team0_pc_pct"].rolling(win, min_periods=1, center=True).mean().to_numpy(dtype=float)

        ax_tl.axhline(50.0, color="#64748B", lw=1.0, ls="--")
        ax_tl.plot(mins, pc_smooth, color="#38BDF8", lw=2.0, label="Team A Rolling Pitch Control %")
        ax_tl.fill_between(mins, 50.0, pc_smooth, where=pc_smooth >= 50.0, color="#38BDF8", alpha=0.28, interpolate=True)
        ax_tl.fill_between(mins, 50.0, pc_smooth, where=pc_smooth < 50.0, color="#F87171", alpha=0.28, interpolate=True)

        # Highlight line-breaking passes on the timeline
        if len(events_df) > 0 and "actual_is_line_breaking" in events_df:
            lb = events_df[events_df["actual_is_line_breaking"].astype(bool)]
            if len(lb) > 0 and "frame_idx" in frames_df:
                f_to_min = dict(zip(frames_df["frame_idx"], frames_df["timestamp_s"] / 60.0))
                lb_mins = [f_to_min[int(rf)] for rf in lb["release_frame"] if int(rf) in f_to_min]
                if lb_mins:
                    ax_tl.scatter(lb_mins, [88.0] * len(lb_mins), marker="*", s=110, color="#FACC15", zorder=5, label="Line-Breaking Pass")

        ax_tl.set_ylim(10.0, 95.0)
        ax_tl.set_xlabel("Match Time (minutes)", color="#CBD5E1", fontsize=9.5)
        ax_tl.set_ylabel("Team A Control %", color="#CBD5E1", fontsize=9.5)
        ax_tl.legend(loc="lower right", facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)
    ax_tl.set_title("Rolling Spearman Pitch Control Timeline", color="#F8FAFC", fontsize=11, fontweight="bold")

    # Panel 2: Territorial Dominance Comparison
    t0_pc = float(valid["team0_pc_pct"].mean()) if len(valid) and valid["team0_pc_pct"].notna().any() else 50.0
    t1_pc = 100.0 - t0_pc
    t0_att = float(valid["team0_att_third_pct"].mean()) if len(valid) and valid["team0_att_third_pct"].notna().any() else 50.0
    t1_att = float(valid["team1_att_third_pct"].mean()) if len(valid) and valid["team1_att_third_pct"].notna().any() else 50.0

    cats = ["Overall Pitch Control %", "Attacking-Third Control %"]
    y_pos = np.arange(len(cats))
    h = 0.34
    ax_bar.barh(y_pos - h / 2, [t0_pc, t0_att], height=h, color="#38BDF8", label="Team A")
    ax_bar.barh(y_pos + h / 2, [t1_pc, t1_att], height=h, color="#F87171", label="Team B")
    for idx, (v0, v1) in enumerate([(t0_pc, t1_pc), (t0_att, t1_att)]):
        ax_bar.text(v0 + 1.5, idx - h / 2, f"{v0:.1f}%", va="center", color="#F8FAFC", fontsize=9, fontweight="bold")
        ax_bar.text(v1 + 1.5, idx + h / 2, f"{v1:.1f}%", va="center", color="#F8FAFC", fontsize=9, fontweight="bold")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(cats, color="#F8FAFC")
    ax_bar.set_xlim(0.0, 108.0)
    ax_bar.legend(loc="lower right", facecolor="#0F172A", edgecolor="#334155", labelcolor="#F8FAFC", fontsize=8.5)
    ax_bar.set_title("Territorial Dominance", color="#F8FAFC", fontsize=11, fontweight="bold")

    # Panel 3: Passing-Lane & Decision KPIs
    ax_pass.axis("off")
    n_ev = int(len(events_df))
    n_comp = int((events_df["outcome"] == "completed").sum()) if n_ev else 0
    n_lb = int(events_df["actual_is_line_breaking"].sum()) if n_ev else 0
    avg_risk = float(events_df["actual_interception_risk"].mean() * 100.0) if n_ev else 0.0
    opt_pct = float(events_df["chose_top_option"].mean() * 100.0) if n_ev else 0.0
    valid_pct = float(frames_df["homography_valid"].mean() * 100.0) if len(frames_df) else 0.0
    dur_min = float(frames_df["timestamp_s"].max() / 60.0) if len(frames_df) else 0.0

    lines = [
        f"Match Analyzed        :  {dur_min:.1f} min  ({len(frames_df):,} frames)",
        f"Valid Wide-Angle View :  {valid_pct:.1f}% of frames",
        f"Detected Pass Events  :  {n_ev}  ({n_comp} completed / {n_ev - n_comp} intercepted)",
        f"Pass Completion Rate  :  {(n_comp / max(n_ev, 1)) * 100.0:.1f}%",
        f"Line-Breaking Passes  :  {n_lb}",
        f"Avg Interception Risk :  {avg_risk:.1f}%",
        f"Chose #1 Ranked Option:  {opt_pct:.1f}%",
    ]
    ax_pass.text(
        0.06, 0.88, "Match Passing & Calibration KPIs",
        color="#F8FAFC", fontsize=11, fontweight="bold", transform=ax_pass.transAxes,
    )
    ax_pass.text(
        0.06, 0.72, "\n".join(lines),
        color="#E2E8F0", fontsize=10, family="monospace", va="top",
        linespacing=1.65, transform=ax_pass.transAxes,
    )

    fig.suptitle(title, color="#F8FAFC", fontsize=13, fontweight="bold", y=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path
