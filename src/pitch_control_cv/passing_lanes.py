"""Pure-physics passing-lane interception risk, line-breaking detection & option ranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import PhysicsConfig
from .kinematics import PlayerKinematics
from .pitch_control import PitchControlSurface
from .pitch_geometry import FifaPitchConfig


@dataclass
class PassOption:
    """Evaluated passing option from the ball carrier to a visible teammate."""

    passer_id: int
    receiver_id: int
    team_id: int
    passer_xy: tuple[float, float]
    receiver_xy: tuple[float, float]
    pass_distance_m: float
    ball_travel_time_s: float
    interception_risk: float            # [0, 1] probability an opponent intercepts along the lane
    completion_prob: float              # 1 - interception_risk
    target_pitch_control: float         # [0, 1] Spearman Pitch Control at receiver
    progression_gain_m: float           # forward meters gained toward opponent goal
    danger_gain: float                  # analytical geometric danger increase
    opponents_bypassed: int             # total defenders bypassed along attacking axis
    corridor_defenders_bypassed: int    # defenders bypassed within pass corridor
    is_line_breaking: bool              # crosses a defensive line or >=2 corridor defenders
    pass_score: float                   # composite pure-physics tactical value score
    rank: int                           # 1 = best option on this frame
    top_interceptor_id: Optional[int]   # tracker_id of most dangerous defender
    pinch_point_xy: Optional[tuple[float, float]]  # waypoint of highest interception hazard


def analytical_danger_value(
    xy: np.ndarray,
    pitch_config: FifaPitchConfig,
    attacks_right: bool,
) -> float:
    """Pure-geometry territorial danger value in [0, 1] based on goal proximity & centrality.

    Combines exponential decay with distance to opponent goal center and a Gaussian
    centrality factor favoring Zone 14 / central penalty-box lanes. Zero ML required.
    """
    goal = pitch_config.goal_center(attacks_right=attacks_right)
    dist_goal = float(np.linalg.norm(xy - goal))
    # Exponential goal-proximity threat (peaks at 1.0 near 6-yard box, decays over pitch length)
    prox = float(np.exp(-dist_goal / 28.0))
    # Centrality bonus (higher near y = W/2, milder out wide)
    y_norm = abs(float(xy[1]) - pitch_config.width / 2.0) / (pitch_config.width / 2.0)
    centrality = 0.72 + 0.28 * float(np.exp(-1.8 * (y_norm ** 2)))
    # Smooth attacking progression term
    x_prog = (
        float(xy[0]) / pitch_config.length
        if attacks_right
        else (pitch_config.length - float(xy[0])) / pitch_config.length
    )
    x_prog = float(np.clip(x_prog, 0.0, 1.0))
    return float(np.clip(0.75 * prox * centrality + 0.25 * (x_prog ** 1.4), 0.0, 1.0))


def _evaluate_corridor_interception(
    p_start: np.ndarray,
    p_end: np.ndarray,
    defenders: list[PlayerKinematics],
    physics_config: PhysicsConfig,
) -> tuple[float, Optional[int], Optional[tuple[float, float]]]:
    """Compute velocity-aware interception probability along K waypoints of the pass ray.

    At each waypoint q_k along the pass segment (s in [0.15, 1.0]):
      - Ball arrival time: t_ball(k) = ||q_k - p_start|| / v_ball
      - Defender d arrival time: tau_d(k) = t_react + ||q_k - (p_d + v_d * t_react)|| / v_max
        (with reduced reaction time if defender is already moving directly toward q_k).
      - Per-defender interception probability at q_k:
        p_{d,k} = sigmoid((pi / (sqrt(3) * sigma)) * (t_ball(k) - tau_d(k)))
    We take the worst-case (peak hazard) waypoint combined smoothly with the complementary
    survival product across defenders at that pinch point.
    """
    if not defenders:
        return 0.02, None, None

    k_pts = max(physics_config.lane_sample_points, 5)
    s = np.linspace(0.15, 1.0, k_pts, dtype=np.float32)[:, None]  # (K, 1)
    waypoints = p_start[None, :] + s * (p_end - p_start)[None, :] # (K, 2)

    v_ball = max(float(physics_config.ball_pass_speed_mps), 1.0)
    v_max = max(float(physics_config.max_player_speed_mps), 0.5)
    t_react = float(physics_config.reaction_time_s)
    sigma = max(float(physics_config.tti_sigma_s), 0.05)
    scale = float(np.pi / (np.sqrt(3.0) * sigma))

    seg_dists = np.linalg.norm(waypoints - p_start[None, :], axis=1)  # (K,)
    t_ball = seg_dists / v_ball                                       # (K,)

    def_pos = np.array([[d.x, d.y] for d in defenders], dtype=np.float32)    # (D, 2)
    def_vel = np.array([[d.vx, d.vy] for d in defenders], dtype=np.float32)  # (D, 2)
    def_ids = [d.tracker_id for d in defenders]

    # Reaction-shifted defender positions: (D, 2)
    def_react = def_pos + def_vel * t_react

    # Distance from each defender's reaction point to every waypoint: (D, K)
    dist_dk = np.linalg.norm(
        waypoints[None, :, :] - def_react[:, None, :],
        axis=2,
    )
    tau_dk = t_react + dist_dk / v_max  # (D, K)

    # Also check immediate physical blocking (defender already standing on the pass line)
    raw_dist_dk = np.linalg.norm(
        waypoints[None, :, :] - def_pos[:, None, :],
        axis=2,
    )
    # Effective time-to-intercept is min of reaction-shifted travel and immediate reach
    imm_tau_dk = raw_dist_dk / v_max
    eff_tau_dk = np.where(raw_dist_dk < 1.8, np.minimum(tau_dk, imm_tau_dk), tau_dk)

    # Logistic probability that defender d reaches waypoint k before the ball
    logits = np.clip(scale * (t_ball[None, :] - eff_tau_dk), -20.0, 20.0)
    prob_dk = 1.0 / (1.0 + np.exp(-logits))  # (D, K)

    # Combined probability at each waypoint k that AT LEAST ONE defender intercepts
    prob_k = 1.0 - np.prod(1.0 - prob_dk, axis=0)  # (K,)

    # Peak hazard waypoint (pinch point) + small integral contribution from other risky points
    peak_k = int(np.argmax(prob_k))
    peak_risk = float(prob_k[peak_k])
    mean_top3 = float(np.mean(np.sort(prob_k)[-min(3, k_pts):]))
    total_risk = float(np.clip(0.75 * peak_risk + 0.25 * mean_top3, 0.0, 0.995))

    top_def_idx = int(np.argmax(prob_dk[:, peak_k]))
    pinch_xy = (float(waypoints[peak_k, 0]), float(waypoints[peak_k, 1]))
    return total_risk, def_ids[top_def_idx], pinch_xy


def _count_bypassed_and_line_breaking(
    p_start: np.ndarray,
    p_end: np.ndarray,
    defenders: list[PlayerKinematics],
    attacks_right: bool,
    corridor_half_width_m: float,
    line_cluster_depth_m: float,
) -> tuple[int, int, bool]:
    """Count total & corridor opponents bypassed and flag line-breaking passes."""
    if not defenders:
        return 0, 0, False

    sign = 1.0 if attacks_right else -1.0
    x_start = sign * float(p_start[0])
    x_end = sign * float(p_end[0])

    # Only forward passes can bypass opponents
    if x_end <= x_start + 1.0:
        return 0, 0, False

    seg = p_end - p_start
    seg_len = float(np.linalg.norm(seg))
    if seg_len < 1e-6:
        return 0, 0, False
    seg_unit = seg / seg_len

    bypassed_x: list[float] = []
    corridor_count = 0

    for d in defenders:
        dx_att = sign * d.x
        if x_start < dx_att < x_end:
            bypassed_x.append(dx_att)
            # Perpendicular distance from defender to pass segment
            rel = d.pos - p_start
            proj = float(np.dot(rel, seg_unit))
            if 0.0 <= proj <= seg_len:
                perp = float(np.linalg.norm(rel - proj * seg_unit))
                if perp <= corridor_half_width_m:
                    corridor_count += 1

    total_bypassed = len(bypassed_x)
    # Line-breaking if pass splits >= 2 corridor defenders OR crosses a compact defensive line
    # (>= 2 bypassed opponents clustered within line_cluster_depth_m along attacking x)
    crossed_line = False
    if total_bypassed >= 2:
        xs = sorted(bypassed_x)
        for i in range(len(xs) - 1):
            if xs[i + 1] - xs[i] <= line_cluster_depth_m:
                crossed_line = True
                break

    is_line_breaking = (corridor_count >= 2) or (crossed_line and corridor_count >= 1)
    return total_bypassed, corridor_count, is_line_breaking


def evaluate_passing_options(
    passer: PlayerKinematics,
    players: list[PlayerKinematics],
    pitch_control: Optional[PitchControlSurface],
    pitch_config: FifaPitchConfig,
    physics_config: PhysicsConfig,
    attacks_right: bool,
) -> list[PassOption]:
    """Score and rank every visible teammate as a passing option from ``passer``."""
    team_id = passer.team_id
    teammates = [
        p for p in players
        if p.team_id == team_id and p.tracker_id != passer.tracker_id
    ]
    defenders = [p for p in players if p.team_id in (0, 1) and p.team_id != team_id]

    if not teammates:
        return []

    p_start = passer.pos
    start_danger = analytical_danger_value(p_start, pitch_config, attacks_right)
    sign = 1.0 if attacks_right else -1.0
    v_ball = max(float(physics_config.ball_pass_speed_mps), 1.0)

    options: list[PassOption] = []
    for mate in teammates:
        p_end = mate.pos
        dist = float(np.linalg.norm(p_end - p_start))
        if dist < physics_config.min_pass_distance_m or dist > physics_config.max_pass_distance_m:
            continue

        travel_time = dist / v_ball
        # Lead-pass receiver estimate (short fraction of travel time)
        p_recv_eval = p_end + mate.vel * min(travel_time * 0.35, 0.5)
        p_recv_eval[0] = float(np.clip(p_recv_eval[0], 0.0, pitch_config.length))
        p_recv_eval[1] = float(np.clip(p_recv_eval[1], 0.0, pitch_config.width))

        risk, top_def_id, pinch_xy = _evaluate_corridor_interception(
            p_start=p_start,
            p_end=p_end,
            defenders=defenders,
            physics_config=physics_config,
        )
        completion_prob = 1.0 - risk

        target_pc = (
            pitch_control.sample_at(float(p_recv_eval[0]), float(p_recv_eval[1]), team_id)
            if pitch_control is not None
            else 0.5
        )
        prog_m = sign * float(p_end[0] - p_start[0])
        end_danger = analytical_danger_value(p_end, pitch_config, attacks_right)
        danger_gain = end_danger - start_danger

        total_byp, corr_byp, is_lb = _count_bypassed_and_line_breaking(
            p_start=p_start,
            p_end=p_end,
            defenders=defenders,
            attacks_right=attacks_right,
            corridor_half_width_m=physics_config.corridor_half_width_m,
            line_cluster_depth_m=physics_config.line_cluster_depth_m,
        )

        # Pure-physics tactical pass value score:
        # Expected value = P(complete) * (target space control + progression/danger + line-break bonus)
        lb_bonus = 0.20 if is_lb else (0.06 * corr_byp)
        prog_bonus = float(np.clip(prog_m / 35.0, -0.15, 0.45))
        raw_reward = (
            0.35 * target_pc
            + 0.45 * max(danger_gain + 0.15, 0.0)
            + 0.20 * max(prog_bonus + 0.15, 0.0)
            + lb_bonus
        )
        pass_score = float(completion_prob * raw_reward)

        options.append(
            PassOption(
                passer_id=passer.tracker_id,
                receiver_id=mate.tracker_id,
                team_id=team_id,
                passer_xy=(passer.x, passer.y),
                receiver_xy=(mate.x, mate.y),
                pass_distance_m=dist,
                ball_travel_time_s=travel_time,
                interception_risk=risk,
                completion_prob=completion_prob,
                target_pitch_control=target_pc,
                progression_gain_m=prog_m,
                danger_gain=danger_gain,
                opponents_bypassed=total_byp,
                corridor_defenders_bypassed=corr_byp,
                is_line_breaking=is_lb,
                pass_score=pass_score,
                rank=0,
                top_interceptor_id=top_def_id,
                pinch_point_xy=pinch_xy,
            )
        )

    options.sort(key=lambda o: o.pass_score, reverse=True)
    for idx, opt in enumerate(options, start=1):
        opt.rank = idx
    return options
