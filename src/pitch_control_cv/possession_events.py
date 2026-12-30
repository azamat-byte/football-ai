"""Hysteresis-stabilized ball possession tracking & actual-vs-optimal pass-event detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import PhysicsConfig
from .kinematics import PlayerKinematics
from .passing_lanes import PassOption
from .tracker import BallState


@dataclass
class PossessionState:
    """Ball-carrier state on the current frame."""

    carrier_id: Optional[int]
    team_id: Optional[int]
    ball_dist_m: float
    in_flight: bool


@dataclass
class PassEvent:
    """Detected discrete pass event comparing the actual target vs. optimal option."""

    event_id: int
    release_frame: int
    arrival_frame: int
    passer_id: int
    receiver_id: int
    team_id: int
    outcome: str                       # "completed" or "intercepted"
    actual_distance_m: float
    actual_interception_risk: float
    actual_pass_score: float
    actual_opponents_bypassed: int
    actual_is_line_breaking: bool
    best_option_receiver_id: Optional[int]
    best_option_risk: float
    best_option_score: float
    best_option_is_line_breaking: bool
    score_delta_vs_best: float         # actual_pass_score - best_option_score (<= 0)
    chose_top_option: bool


class PossessionAndPassDetector:
    """Tracks ball possession with temporal hysteresis and segments discrete pass events."""

    def __init__(
        self,
        config: PhysicsConfig,
        fps: float = 25.0,
        start_event_counter: int = 0,
    ) -> None:
        self.config = config
        self.fps = max(float(fps), 1.0)
        self._current_carrier_id: Optional[int] = None
        self._current_team_id: Optional[int] = None
        self._candidate_id: Optional[int] = None
        self._candidate_streak: int = 0

        # Snapshot of last confirmed possession before the ball entered flight
        self._last_carrier: Optional[PlayerKinematics] = None
        self._last_carrier_frame: int = -1
        self._last_options: list[PassOption] = []
        self._ball_in_flight: bool = False
        self._event_counter: int = start_event_counter
        self.events: list[PassEvent] = []

    def reset(self) -> None:
        self._current_carrier_id = None
        self._current_team_id = None
        self._candidate_id = None
        self._candidate_streak = 0
        self._last_carrier = None
        self._last_carrier_frame = -1
        self._last_options = []
        self._ball_in_flight = False

    def _find_nearest_player(
        self,
        players: list[PlayerKinematics],
        ball: BallState,
    ) -> tuple[Optional[PlayerKinematics], float]:
        active = [p for p in players if p.team_id in (0, 1)]
        if not active:
            return None, float("inf")
        bpos = ball.pos
        best_p = None
        best_d = float("inf")
        for p in active:
            d = float(np.linalg.norm(p.pos - bpos))
            if d < best_d:
                best_d = d
                best_p = p
        return best_p, best_d

    def update(
        self,
        frame_idx: int,
        players: list[PlayerKinematics],
        ball: Optional[BallState],
    ) -> tuple[PossessionState, Optional[PassEvent]]:
        """Update possession state and emit a PassEvent when a pass arrives."""
        if ball is None:
            return (
                PossessionState(
                    carrier_id=self._current_carrier_id,
                    team_id=self._current_team_id,
                    ball_dist_m=float("inf"),
                    in_flight=self._ball_in_flight,
                ),
                None,
            )

        nearest, dist = self._find_nearest_player(players, ball)
        radius = self.config.possession_radius_m
        hyst = max(self.config.possession_hysteresis_frames, 1)
        new_event: Optional[PassEvent] = None

        if nearest is not None and dist <= radius:
            if nearest.tracker_id == self._current_carrier_id:
                self._candidate_id = None
                self._candidate_streak = 0
                self._ball_in_flight = False
            else:
                if nearest.tracker_id == self._candidate_id:
                    self._candidate_streak += 1
                else:
                    self._candidate_id = nearest.tracker_id
                    self._candidate_streak = 1

                if self._candidate_streak >= hyst:
                    # Confirmed new ball carrier! Check if a pass just completed/intercepted
                    if (
                        self._last_carrier is not None
                        and nearest.tracker_id != self._last_carrier.tracker_id
                    ):
                        pass_dist = float(
                            np.linalg.norm(nearest.pos - self._last_carrier.pos)
                        )
                        flight_s = (frame_idx - self._last_carrier_frame) / self.fps
                        if (
                            pass_dist >= self.config.min_pass_distance_m
                            and flight_s >= self.config.min_pass_flight_s
                        ):
                            new_event = self._build_pass_event(
                                release_frame=self._last_carrier_frame,
                                arrival_frame=frame_idx,
                                passer=self._last_carrier,
                                receiver=nearest,
                                pass_dist=pass_dist,
                                options=self._last_options,
                            )
                            self.events.append(new_event)

                    self._current_carrier_id = nearest.tracker_id
                    self._current_team_id = nearest.team_id
                    self._ball_in_flight = False
                    self._candidate_id = None
                    self._candidate_streak = 0
        else:
            # Ball is outside possession radius -> in flight
            self._candidate_id = None
            self._candidate_streak = 0
            if self._current_carrier_id is not None:
                self._ball_in_flight = True
                self._current_carrier_id = None

        return (
            PossessionState(
                carrier_id=self._current_carrier_id,
                team_id=self._current_team_id,
                ball_dist_m=dist,
                in_flight=self._ball_in_flight,
            ),
            new_event,
        )

    def record_carrier_snapshot(
        self,
        frame_idx: int,
        carrier: PlayerKinematics,
        options: list[PassOption],
    ) -> None:
        """Save the carrier's passing-option table while they hold the ball."""
        self._last_carrier = carrier
        self._last_carrier_frame = frame_idx
        self._last_options = list(options)

    def _build_pass_event(
        self,
        release_frame: int,
        arrival_frame: int,
        passer: PlayerKinematics,
        receiver: PlayerKinematics,
        pass_dist: float,
        options: list[PassOption],
    ) -> PassEvent:
        self._event_counter += 1
        outcome = "completed" if receiver.team_id == passer.team_id else "intercepted"
        best_opt = options[0] if options else None
        actual_opt = next(
            (o for o in options if o.receiver_id == receiver.tracker_id),
            None,
        )
        # At low sample FPS (e.g. 5 FPS), ByteTrack can reassign a receiver's ID mid-flight;
        # fall back to nearest release-frame passing target within 6.5 m of arrival position.
        if actual_opt is None and outcome == "completed" and options:
            recv_xy = receiver.pos
            nearest_opt = min(
                options,
                key=lambda o: float(np.linalg.norm(np.array(o.receiver_xy, dtype=np.float32) - recv_xy)),
            )
            if float(np.linalg.norm(np.array(nearest_opt.receiver_xy, dtype=np.float32) - recv_xy)) <= 6.5:
                actual_opt = nearest_opt

        actual_risk = actual_opt.interception_risk if actual_opt else (0.85 if outcome == "intercepted" else 0.25)
        actual_score = actual_opt.pass_score if actual_opt else 0.0
        actual_byp = actual_opt.opponents_bypassed if actual_opt else 0
        actual_lb = actual_opt.is_line_breaking if actual_opt else False

        best_id = best_opt.receiver_id if best_opt else None
        best_risk = best_opt.interception_risk if best_opt else 0.0
        best_score = best_opt.pass_score if best_opt else actual_score
        best_lb = best_opt.is_line_breaking if best_opt else False

        matched_receiver_id = actual_opt.receiver_id if actual_opt is not None else receiver.tracker_id

        return PassEvent(
            event_id=self._event_counter,
            release_frame=release_frame,
            arrival_frame=arrival_frame,
            passer_id=passer.tracker_id,
            receiver_id=receiver.tracker_id,
            team_id=passer.team_id,
            outcome=outcome,
            actual_distance_m=pass_dist,
            actual_interception_risk=actual_risk,
            actual_pass_score=actual_score,
            actual_opponents_bypassed=actual_byp,
            actual_is_line_breaking=actual_lb,
            best_option_receiver_id=best_id,
            best_option_risk=best_risk,
            best_option_score=best_score,
            best_option_is_line_breaking=best_lb,
            score_delta_vs_best=float(actual_score - best_score),
            chose_top_option=(best_id is not None and matched_receiver_id == best_id),
        )
