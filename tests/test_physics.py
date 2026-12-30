"""Unit tests for Spearman Pitch Control, passing-lane physics, and pass-event detection."""

from __future__ import annotations

import time

import numpy as np

from pitch_control_cv.config import PhysicsConfig
from pitch_control_cv.kinematics import PlayerKinematics
from pitch_control_cv.passing_lanes import evaluate_passing_options
from pitch_control_cv.pitch_control import compute_pitch_control
from pitch_control_cv.pitch_geometry import FifaPitchConfig
from pitch_control_cv.possession_events import PossessionAndPassDetector
from pitch_control_cv.tracker import BallState


def _player(
    tid: int,
    team: int,
    x: float,
    y: float,
    vx: float = 0.0,
    vy: float = 0.0,
) -> PlayerKinematics:
    return PlayerKinematics(
        tracker_id=tid,
        class_id=2,
        team_id=team,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        speed=float(np.hypot(vx, vy)),
        bbox_xyxy=(0.0, 0.0, 10.0, 20.0),
        foot_px=(5.0, 20.0),
    )


def test_spearman_pitch_control_symmetry_bounds_and_velocity_shift() -> None:
    pitch = FifaPitchConfig()
    cfg = PhysicsConfig()
    ball = np.array([52.5, 34.0], dtype=np.float32)

    # 1. Exact mirror symmetry -> 50% / 50%
    p_sym = [
        _player(1, 0, 40.0, 34.0),
        _player(2, 1, 65.0, 34.0),
    ]
    t0 = time.perf_counter()
    surf = compute_pitch_control(p_sym, ball, pitch, cfg, team_0_attacks_right=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert surf.ppcf_team0.shape == (cfg.grid_y, cfg.grid_x)
    assert float(surf.ppcf_team0.min()) >= 0.0
    assert float(surf.ppcf_team0.max()) <= 1.0
    assert np.isclose(surf.team0_control_pct, 50.0, atol=1.0)
    assert np.isclose(surf.sample_at(52.5, 34.0, team_id=0), 0.5, atol=0.05)
    assert elapsed_ms < 50.0

    # 2. Velocity advantage: Team 0 sprints toward the center -> controls center > 0.5
    p_vel = [
        _player(1, 0, 40.0, 34.0, vx=6.0, vy=0.0),
        _player(2, 1, 65.0, 34.0, vx=0.0, vy=0.0),
    ]
    surf_vel = compute_pitch_control(p_vel, ball, pitch, cfg, team_0_attacks_right=True)
    assert surf_vel.sample_at(52.5, 34.0, team_id=0) > 0.65
    assert surf_vel.team0_control_pct > 51.5


def test_passing_lane_interception_risk_and_line_breaking() -> None:
    pitch = FifaPitchConfig()
    cfg = PhysicsConfig()

    passer = _player(10, 0, 45.0, 34.0)
    open_mate = _player(7, 0, 62.0, 14.0)       # wide open lane
    blocked_mate = _player(9, 0, 65.0, 34.0)    # defender directly in corridor

    # Defensive line of 2 defenders around x=55m, one standing right on the lane to #9
    def_blocking = _player(14, 1, 55.0, 34.0, vx=-1.0, vy=0.0)
    def_partner = _player(15, 1, 56.0, 40.0, vx=0.0, vy=0.0)
    players = [passer, open_mate, blocked_mate, def_blocking, def_partner]

    pc = compute_pitch_control(players, passer.pos, pitch, cfg, team_0_attacks_right=True)
    options = evaluate_passing_options(passer, players, pc, pitch, cfg, attacks_right=True)

    opt_open = next(o for o in options if o.receiver_id == 7)
    opt_blocked = next(o for o in options if o.receiver_id == 9)

    assert opt_open.interception_risk < 0.25
    assert opt_blocked.interception_risk > 0.75
    assert opt_blocked.opponents_bypassed == 2
    assert opt_blocked.is_line_breaking is True
    assert opt_blocked.top_interceptor_id == 14

    # Monotonicity check: defender sprinting TOWARD open lane increases its risk vs away
    def_toward = _player(16, 1, 54.0, 29.0, vx=0.0, vy=-5.5)
    def_away = _player(16, 1, 54.0, 29.0, vx=0.0, vy=5.5)

    opts_toward = evaluate_passing_options(passer, [passer, open_mate, def_toward], None, pitch, cfg, attacks_right=True)
    opts_away = evaluate_passing_options(passer, [passer, open_mate, def_away], None, pitch, cfg, attacks_right=True)
    assert opts_toward[0].interception_risk > opts_away[0].interception_risk


def test_possession_and_pass_event_detection() -> None:
    pitch = FifaPitchConfig()
    cfg = PhysicsConfig(possession_hysteresis_frames=2, min_pass_distance_m=5.0)
    det = PossessionAndPassDetector(cfg)

    p_passer = _player(8, 0, 40.0, 34.0)
    p_recv = _player(10, 0, 58.0, 34.0)
    players = [p_passer, p_recv]

    # Frames 0..3: ball held by #8
    for f in range(4):
        b = BallState(40.5, 34.0, 0.0, 0.0, True, 0)
        pos_state, ev = det.update(f, players, b)
        assert ev is None
        if pos_state.carrier_id == 8:
            opts = evaluate_passing_options(p_passer, players, None, pitch, cfg, attacks_right=True)
            det.record_carrier_snapshot(f, p_passer, opts)

    # Frames 4..8: ball in flight
    for f in range(4, 9):
        frac = (f - 3) / 6.0
        b = BallState(40.5 + frac * 17.0, 34.0, 15.0, 0.0, True, 0)
        pos_state, ev = det.update(f, players, b)
        assert pos_state.in_flight
        assert ev is None

    # Frames 9..11: ball arrives at #10 -> PassEvent emitted on frame 10 (after hysteresis=2)
    emitted = []
    for f in range(9, 12):
        b = BallState(58.0, 34.0, 0.0, 0.0, True, 0)
        _, ev = det.update(f, players, b)
        if ev is not None:
            emitted.append(ev)

    assert len(emitted) == 1
    ev = emitted[0]
    assert ev.passer_id == 8
    assert ev.receiver_id == 10
    assert ev.outcome == "completed"
    assert ev.chose_top_option is True
    assert ev.actual_distance_m >= 17.0
