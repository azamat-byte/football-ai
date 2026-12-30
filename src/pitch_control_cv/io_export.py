"""Structured Parquet & JSON telemetry export for offline analysis and Streamlit inspection."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from .possession_events import PassEvent


class TelemetryExporter:
    """Accumulates per-frame metrics, tracks, passing options, and events -> Parquet/JSON."""

    def __init__(self, output_dir: Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.frame_rows: list[dict[str, Any]] = []
        self.track_rows: list[dict[str, Any]] = []
        self.option_rows: list[dict[str, Any]] = []

    def add_frame(
        self,
        frame_idx: int,
        timestamp_s: float,
        homography_valid: bool,
        is_camera_cut: bool,
        num_keypoints: int,
        reproj_err_m: float,
        ball_x: float | None,
        ball_y: float | None,
        ball_vx: float | None,
        ball_vy: float | None,
        ball_detected: bool,
        carrier_id: int | None,
        possession_team: int | None,
        team0_pc_pct: float | None,
        team1_pc_pct: float | None,
        team0_att_third_pct: float | None,
        team1_att_third_pct: float | None,
        team_0_attacks_right: bool,
    ) -> None:
        self.frame_rows.append(
            {
                "frame_idx": frame_idx,
                "timestamp_s": timestamp_s,
                "homography_valid": homography_valid,
                "is_camera_cut": is_camera_cut,
                "num_keypoints": num_keypoints,
                "reproj_err_m": reproj_err_m,
                "ball_x": ball_x,
                "ball_y": ball_y,
                "ball_vx": ball_vx,
                "ball_vy": ball_vy,
                "ball_detected": ball_detected,
                "carrier_id": carrier_id,
                "possession_team": possession_team,
                "team0_pc_pct": team0_pc_pct,
                "team1_pc_pct": team1_pc_pct,
                "team0_att_third_pct": team0_att_third_pct,
                "team1_att_third_pct": team1_att_third_pct,
                "team_0_attacks_right": team_0_attacks_right,
            }
        )

    def add_tracks(self, frame_idx: int, players: list[Any]) -> None:
        for p in players:
            self.track_rows.append(
                {
                    "frame_idx": frame_idx,
                    "tracker_id": p.tracker_id,
                    "class_id": p.class_id,
                    "team_id": p.team_id,
                    "x": p.x,
                    "y": p.y,
                    "vx": p.vx,
                    "vy": p.vy,
                    "speed": p.speed,
                }
            )

    def add_pass_options(self, frame_idx: int, options: list[Any]) -> None:
        for o in options:
            self.option_rows.append(
                {
                    "frame_idx": frame_idx,
                    "passer_id": o.passer_id,
                    "receiver_id": o.receiver_id,
                    "team_id": o.team_id,
                    "passer_x": o.passer_xy[0],
                    "passer_y": o.passer_xy[1],
                    "receiver_x": o.receiver_xy[0],
                    "receiver_y": o.receiver_xy[1],
                    "pass_distance_m": o.pass_distance_m,
                    "ball_travel_time_s": o.ball_travel_time_s,
                    "interception_risk": o.interception_risk,
                    "completion_prob": o.completion_prob,
                    "target_pitch_control": o.target_pitch_control,
                    "progression_gain_m": o.progression_gain_m,
                    "danger_gain": o.danger_gain,
                    "opponents_bypassed": o.opponents_bypassed,
                    "corridor_defenders_bypassed": o.corridor_defenders_bypassed,
                    "is_line_breaking": o.is_line_breaking,
                    "pass_score": o.pass_score,
                    "rank": o.rank,
                    "top_interceptor_id": o.top_interceptor_id,
                }
            )

    def flush(self, pass_events: list[PassEvent], metadata: dict[str, Any]) -> dict[str, Path]:
        """Write Parquet tables and run metadata JSON to disk."""
        paths: dict[str, Path] = {}

        frames_df = pd.DataFrame(self.frame_rows)
        paths["frames"] = self.output_dir / "frames.parquet"
        frames_df.to_parquet(paths["frames"], index=False)

        tracks_df = pd.DataFrame(
            self.track_rows,
            columns=["frame_idx", "tracker_id", "class_id", "team_id", "x", "y", "vx", "vy", "speed"],
        )
        paths["tracks"] = self.output_dir / "tracks.parquet"
        tracks_df.to_parquet(paths["tracks"], index=False)

        options_df = pd.DataFrame(
            self.option_rows,
            columns=[
                "frame_idx", "passer_id", "receiver_id", "team_id",
                "passer_x", "passer_y", "receiver_x", "receiver_y",
                "pass_distance_m", "ball_travel_time_s", "interception_risk",
                "completion_prob", "target_pitch_control", "progression_gain_m",
                "danger_gain", "opponents_bypassed", "corridor_defenders_bypassed",
                "is_line_breaking", "pass_score", "rank", "top_interceptor_id",
            ],
        )
        paths["pass_options"] = self.output_dir / "pass_options.parquet"
        options_df.to_parquet(paths["pass_options"], index=False)

        events_df = pd.DataFrame([asdict(e) for e in pass_events])
        paths["pass_events"] = self.output_dir / "pass_events.parquet"
        events_df.to_parquet(paths["pass_events"], index=False)

        paths["metadata"] = self.output_dir / "run_metadata.json"
        paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return paths
