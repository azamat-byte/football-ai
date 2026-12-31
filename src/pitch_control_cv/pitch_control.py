"""Vectorized Spearman (2018) velocity-based Potential Pitch Control Field (PPCF)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import PhysicsConfig
from .kinematics import PlayerKinematics
from .pitch_geometry import FifaPitchConfig


@dataclass
class PitchControlSurface:
    """Computed 2D Pitch Control surface and tactical summary metrics."""

    grid_x: np.ndarray               # (nx,) cell center x coordinates [m]
    grid_y: np.ndarray               # (ny,) cell center y coordinates [m]
    ppcf_team0: np.ndarray           # (ny, nx) float32 in [0, 1]
    ppcf_team1: np.ndarray           # (ny, nx) float32 in [0, 1]
    team0_control_pct: float         # overall (or visible-FOV) pitch share [0, 100]
    team1_control_pct: float         # overall (or visible-FOV) pitch share [0, 100]
    team0_att_third_pct: float       # team 0 control in its attacking third [0, 100]
    team1_att_third_pct: float       # team 1 control in its attacking third [0, 100]
    fov_mask: Optional[np.ndarray] = None  # (ny, nx) bool mask inside live camera FOV
    fov_polygon_m: Optional[np.ndarray] = None  # (K, 2) float32 visible pitch polygon [m]

    def sample_at(self, x: float, y: float, team_id: int) -> float:
        """Bilinear interpolation of Pitch Control probability for team_id at (x, y)."""
        surf = self.ppcf_team0 if team_id == 0 else self.ppcf_team1
        gx, gy = self.grid_x, self.grid_y

        cx = float(np.clip(x, gx[0], gx[-1]))
        cy = float(np.clip(y, gy[0], gy[-1]))

        ix1 = int(np.searchsorted(gx, cx, side="right"))
        ix1 = min(max(ix1, 1), len(gx) - 1)
        ix0 = ix1 - 1

        iy1 = int(np.searchsorted(gy, cy, side="right"))
        iy1 = min(max(iy1, 1), len(gy) - 1)
        iy0 = iy1 - 1

        wx = (cx - float(gx[ix0])) / max(float(gx[ix1] - gx[ix0]), 1e-8)
        wy = (cy - float(gy[iy0])) / max(float(gy[iy1] - gy[iy0]), 1e-8)

        v00 = float(surf[iy0, ix0])
        v10 = float(surf[iy0, ix1])
        v01 = float(surf[iy1, ix0])
        v11 = float(surf[iy1, ix1])

        top = (1.0 - wx) * v00 + wx * v10
        bot = (1.0 - wx) * v01 + wx * v11
        return float((1.0 - wy) * top + wy * bot)


def _rasterize_fov_mask(
    fov_polygon_m: Optional[np.ndarray],
    gx: np.ndarray,
    gy: np.ndarray,
    pitch_config: FifaPitchConfig,
) -> Optional[np.ndarray]:
    """Rasterize a metric camera FOV polygon onto the (ny, nx) Pitch Control grid."""
    if fov_polygon_m is None or len(fov_polygon_m) < 3:
        return None
    nx, ny = len(gx), len(gy)
    mask = np.zeros((ny, nx), dtype=np.uint8)
    poly_grid = np.empty_like(fov_polygon_m, dtype=np.float32)
    poly_grid[:, 0] = (fov_polygon_m[:, 0] / pitch_config.length) * (nx - 1)
    poly_grid[:, 1] = (fov_polygon_m[:, 1] / pitch_config.width) * (ny - 1)
    cv2.fillPoly(mask, [np.round(poly_grid).astype(np.int32)], 1)
    bool_mask = mask.astype(bool)
    if np.count_nonzero(bool_mask) < max(8, int(0.05 * nx * ny)):
        return None
    return bool_mask


def compute_pitch_control(
    players: list[PlayerKinematics],
    ball_pos: Optional[np.ndarray],
    pitch_config: FifaPitchConfig,
    physics_config: PhysicsConfig,
    team_0_attacks_right: bool = True,
    fov_polygon_m: Optional[np.ndarray] = None,
) -> PitchControlSurface:
    """Compute Spearman (2018) Potential Pitch Control Field (PPCF) on a (ny, nx) grid.

    Pure physics & vectorized NumPy:
      1. Each player i reacts for ``t_react`` continuing at current velocity ``v_i``
         to reach ``p_react = p_i + v_i * t_react``.
      2. Expected time-to-intercept grid cell ``r`` is
         ``tau_i(r) = t_react + ||r - p_react|| / v_max``.
      3. Intercept CDF is logistic: ``f_i(T, r) = 1 / (1 + exp(-pi/(sqrt(3)*sigma) * (T - tau_i)))``.
      4. Integrates PPCF forward from ball arrival time ``T_ball(r)`` in steps ``dt``
         until ``PPCF_0 + PPCF_1 >= 1 - tol`` or ``T_max``.
    """
    nx, ny = physics_config.grid_x, physics_config.grid_y
    dx = pitch_config.length / nx
    dy = pitch_config.width / ny
    gx = np.linspace(dx / 2.0, pitch_config.length - dx / 2.0, nx, dtype=np.float32)
    gy = np.linspace(dy / 2.0, pitch_config.width - dy / 2.0, ny, dtype=np.float32)
    XX, YY = np.meshgrid(gx, gy)  # (ny, nx)

    active = [p for p in players if p.team_id in (0, 1)]
    if not active:
        half = np.full((ny, nx), 0.5, dtype=np.float32)
        return PitchControlSurface(
            grid_x=gx,
            grid_y=gy,
            ppcf_team0=half,
            ppcf_team1=half.copy(),
            team0_control_pct=50.0,
            team1_control_pct=50.0,
            team0_att_third_pct=50.0,
            team1_att_third_pct=50.0,
        )

    pos = np.array([[p.x, p.y] for p in active], dtype=np.float32)       # (N, 2)
    vel = np.array([[p.vx, p.vy] for p in active], dtype=np.float32)     # (N, 2)
    teams = np.array([p.team_id for p in active], dtype=np.int32)        # (N,)

    t_react = float(physics_config.reaction_time_s)
    v_max = max(float(physics_config.max_player_speed_mps), 0.5)
    v_ball = max(float(physics_config.ball_pass_speed_mps), 1.0)
    sigma = max(float(physics_config.tti_sigma_s), 0.05)
    dt = float(physics_config.integration_dt_s)
    lam_0 = float(physics_config.lambda_att)
    lam_1 = float(physics_config.lambda_def)

    # Reaction positions: (N, 2)
    p_react = pos + vel * t_react

    # Distances from each player's reaction point to every grid cell: (N, ny, nx)
    diff_x = XX[None, :, :] - p_react[:, 0, None, None]
    diff_y = YY[None, :, :] - p_react[:, 1, None, None]
    dist = np.hypot(diff_x, diff_y)
    tau = t_react + dist / v_max  # (N, ny, nx)

    # Ball travel time to each grid cell: (ny, nx)
    if ball_pos is not None:
        b_dist = np.hypot(XX - float(ball_pos[0]), YY - float(ball_pos[1]))
        t_ball = b_dist / v_ball
    else:
        t_ball = np.zeros((ny, nx), dtype=np.float32)

    is_t0 = teams == 0
    is_t1 = teams == 1
    has_t0 = bool(np.any(is_t0))
    has_t1 = bool(np.any(is_t1))

    # Fast exact shortcuts if only one team is visible
    if has_t0 and not has_t1:
        p0 = np.ones((ny, nx), dtype=np.float32)
        p1 = np.zeros((ny, nx), dtype=np.float32)
    elif has_t1 and not has_t0:
        p0 = np.zeros((ny, nx), dtype=np.float32)
        p1 = np.ones((ny, nx), dtype=np.float32)
    else:
        # Integrate Spearman ODE in float64 using unconditionally stable exponential steps
        scale = float(np.pi / (np.sqrt(3.0) * sigma))
        p0 = np.zeros((ny, nx), dtype=np.float64)
        p1 = np.zeros((ny, nx), dtype=np.float64)

        # Start integration slightly before earliest player/ball arrival
        min_tau = np.minimum(tau[is_t0].min(axis=0), tau[is_t1].min(axis=0))
        t_start = np.maximum(t_ball, min_tau - 3.0 * sigma).astype(np.float64)

        tau_t0 = tau[is_t0].astype(np.float64)  # (N0, ny, nx)
        tau_t1 = tau[is_t1].astype(np.float64)  # (N1, ny, nx)

        n_steps = int(np.ceil(physics_config.max_integration_time_s / dt))
        tol = float(physics_config.convergence_tol)

        for step in range(n_steps):
            T = t_start + step * dt  # (ny, nx)
            rem = np.maximum(1.0 - p0 - p1, 0.0)
            if float(rem.max()) <= tol:
                break

            # Logistic intercept probabilities
            arg0 = np.clip(-scale * (T[None, :, :] - tau_t0), -30.0, 30.0)
            arg1 = np.clip(-scale * (T[None, :, :] - tau_t1), -30.0, 30.0)
            f0 = 1.0 / (1.0 + np.exp(arg0))
            f1 = 1.0 / (1.0 + np.exp(arg1))

            # Hazard rates summed over each team's players
            rate0 = lam_0 * f0.sum(axis=0)
            rate1 = lam_1 * f1.sum(axis=0)
            total_rate = rate0 + rate1

            # Exact exponential integration over [T, T + dt] -> strictly bounded by rem
            step_prob = rem * (1.0 - np.exp(-total_rate * dt))
            share0 = np.divide(
                rate0,
                total_rate,
                out=np.zeros_like(rate0),
                where=total_rate > 1e-12,
            )
            p0 += step_prob * share0
            p1 += step_prob * (1.0 - share0)

        # Normalize residual probability proportionally so p0 + p1 = 1 everywhere
        total = p0 + p1
        unresolved = np.maximum(1.0 - total, 0.0)
        p0 = np.where(total > 1e-6, p0 + unresolved * (p0 / np.maximum(total, 1e-6)), 0.5)
        p0 = np.clip(p0, 0.0, 1.0).astype(np.float32)
        p1 = (1.0 - p0).astype(np.float32)

    # Summary metrics (restricted to visible camera FOV when available so off-screen blind areas don't skew %)
    fov_mask = _rasterize_fov_mask(fov_polygon_m, gx, gy, pitch_config)
    if fov_mask is not None:
        t0_pct = float(p0[fov_mask].mean() * 100.0)
    else:
        t0_pct = float(p0.mean() * 100.0)
    t1_pct = float(100.0 - t0_pct)

    third_left = gx <= (pitch_config.length / 3.0)
    third_right = gx >= (2.0 * pitch_config.length / 3.0)
    t0_att_col = third_right if team_0_attacks_right else third_left
    t1_att_col = third_left if team_0_attacks_right else third_right

    if fov_mask is not None:
        m0 = fov_mask & t0_att_col[None, :]
        m1 = fov_mask & t1_att_col[None, :]
        t0_att_pct = float(p0[m0].mean() * 100.0) if np.any(m0) else float(p0[:, t0_att_col].mean() * 100.0)
        t1_att_pct = float(p1[m1].mean() * 100.0) if np.any(m1) else float(p1[:, t1_att_col].mean() * 100.0)
    else:
        t0_att_pct = float(p0[:, t0_att_col].mean() * 100.0)
        t1_att_pct = float(p1[:, t1_att_col].mean() * 100.0)

    return PitchControlSurface(
        grid_x=gx,
        grid_y=gy,
        ppcf_team0=p0,
        ppcf_team1=p1,
        team0_control_pct=t0_pct,
        team1_control_pct=t1_pct,
        team0_att_third_pct=t0_att_pct,
        team1_att_third_pct=t1_att_pct,
        fov_mask=fov_mask,
        fov_polygon_m=fov_polygon_m,
    )
