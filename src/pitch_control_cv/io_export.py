"""Structured Parquet & JSON telemetry export for offline analysis and Streamlit inspection."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from .possession_events import PassEvent

TRACK_COLUMNS = ["frame_idx", "tracker_id", "class_id", "team_id", "x", "y", "vx", "vy", "speed"]
OPTION_COLUMNS = [
    "frame_idx", "passer_id", "receiver_id", "team_id",
    "passer_x", "passer_y", "receiver_x", "receiver_y",
    "pass_distance_m", "ball_travel_time_s", "interception_risk",
    "completion_prob", "target_pitch_control", "progression_gain_m",
    "danger_gain", "opponents_bypassed", "corridor_defenders_bypassed",
    "is_line_breaking", "pass_score", "rank", "top_interceptor_id",
]
EVENT_COLUMNS = [
    "event_id", "release_frame", "arrival_frame", "passer_id", "receiver_id",
    "team_id", "outcome", "actual_distance_m", "actual_interception_risk",
    "actual_pass_score", "actual_opponents_bypassed", "actual_is_line_breaking",
    "best_option_receiver_id", "best_option_risk", "best_option_score",
    "best_option_is_line_breaking", "score_delta_vs_best", "chose_top_option",
]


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
        """Write Parquet tables and run metadata JSON to disk (in-memory single-shot)."""
        paths: dict[str, Path] = {}

        frames_df = pd.DataFrame(self.frame_rows)
        paths["frames"] = self.output_dir / "frames.parquet"
        frames_df.to_parquet(paths["frames"], index=False)

        tracks_df = pd.DataFrame(self.track_rows, columns=TRACK_COLUMNS)
        paths["tracks"] = self.output_dir / "tracks.parquet"
        tracks_df.to_parquet(paths["tracks"], index=False)

        options_df = pd.DataFrame(self.option_rows, columns=OPTION_COLUMNS)
        paths["pass_options"] = self.output_dir / "pass_options.parquet"
        options_df.to_parquet(paths["pass_options"], index=False)

        events_df = (
            pd.DataFrame([asdict(e) for e in pass_events])
            if pass_events
            else pd.DataFrame(columns=EVENT_COLUMNS)
        )
        paths["pass_events"] = self.output_dir / "pass_events.parquet"
        events_df.to_parquet(paths["pass_events"], index=False)

        paths["metadata"] = self.output_dir / "run_metadata.json"
        paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return paths

    # ------------------------------------------------------------------
    # Constant-RAM Chunked Checkpointing & Crash-Safe Resume (90-Min Mode)
    # ------------------------------------------------------------------

    @staticmethod
    def checkpoint_path(output_dir: Path) -> Path:
        return Path(output_dir) / "checkpoint_state.json"

    @classmethod
    def load_checkpoint(cls, output_dir: Path) -> Optional[dict[str, Any]]:
        cp = cls.checkpoint_path(output_dir)
        if not cp.exists():
            return None
        return json.loads(cp.read_text(encoding="utf-8"))

    def flush_chunk(
        self,
        chunk_idx: int,
        chunk_events: list[PassEvent],
        checkpoint_state: dict[str, Any],
    ) -> Path:
        """Write buffered rows to a numbered Parquet chunk and clear RAM immediately."""
        chunks_dir = self.output_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        if self.frame_rows:
            pd.DataFrame(self.frame_rows).to_parquet(
                chunks_dir / f"frames_{chunk_idx:05d}.parquet", index=False
            )
        if self.track_rows:
            pd.DataFrame(self.track_rows, columns=TRACK_COLUMNS).to_parquet(
                chunks_dir / f"tracks_{chunk_idx:05d}.parquet", index=False
            )
        if self.option_rows:
            pd.DataFrame(self.option_rows, columns=OPTION_COLUMNS).to_parquet(
                chunks_dir / f"pass_options_{chunk_idx:05d}.parquet", index=False
            )
        if chunk_events:
            pd.DataFrame([asdict(e) for e in chunk_events]).to_parquet(
                chunks_dir / f"pass_events_{chunk_idx:05d}.parquet", index=False
            )

        # Free memory immediately for O(1) RAM streaming
        self.frame_rows.clear()
        self.track_rows.clear()
        self.option_rows.clear()

        # Write checkpoint state atomically via temp file
        cp_path = self.checkpoint_path(self.output_dir)
        tmp_path = cp_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(checkpoint_state, indent=2), encoding="utf-8")
        tmp_path.replace(cp_path)
        return cp_path

    def merge_chunks_and_finalize(
        self,
        metadata: dict[str, Any],
    ) -> tuple[dict[str, Path], pd.DataFrame, pd.DataFrame]:
        """Merge all checkpoint chunks into top-level Parquet tables + match_summary.json."""
        chunks_dir = self.output_dir / "chunks"

        def _concat(pattern: str, default_cols: Optional[list[str]] = None) -> pd.DataFrame:
            files = sorted(chunks_dir.glob(pattern)) if chunks_dir.exists() else []
            if not files:
                return pd.DataFrame(columns=default_cols or [])
            dfs = [pd.read_parquet(f) for f in files]
            return pd.concat(dfs, ignore_index=True)

        frames_df = _concat("frames_*.parquet")
        if len(frames_df) > 0:
            frames_df = frames_df.drop_duplicates(subset=["frame_idx"], keep="last").sort_values("frame_idx").reset_index(drop=True)

        tracks_df = _concat("tracks_*.parquet", TRACK_COLUMNS)
        options_df = _concat("pass_options_*.parquet", OPTION_COLUMNS)
        events_df = _concat("pass_events_*.parquet", EVENT_COLUMNS)
        if len(events_df) > 0:
            events_df = events_df.drop_duplicates(subset=["event_id"], keep="last").sort_values("event_id").reset_index(drop=True)

        paths: dict[str, Path] = {}
        paths["frames"] = self.output_dir / "frames.parquet"
        frames_df.to_parquet(paths["frames"], index=False)

        paths["tracks"] = self.output_dir / "tracks.parquet"
        tracks_df.to_parquet(paths["tracks"], index=False)

        paths["pass_options"] = self.output_dir / "pass_options.parquet"
        options_df.to_parquet(paths["pass_options"], index=False)

        paths["pass_events"] = self.output_dir / "pass_events.parquet"
        events_df.to_parquet(paths["pass_events"], index=False)

        # Match-level summary JSON
        summary = compute_match_summary(frames_df, events_df)
        paths["match_summary"] = self.output_dir / "match_summary.json"
        paths["match_summary"].write_text(json.dumps(summary, indent=2), encoding="utf-8")

        metadata = dict(metadata)
        metadata["num_pass_events"] = int(len(events_df))
        metadata["total_frames"] = int(len(frames_df))
        metadata["valid_homography_frames"] = int(frames_df["homography_valid"].sum()) if len(frames_df) else 0
        paths["metadata"] = self.output_dir / "run_metadata.json"
        paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return paths, frames_df, events_df


def compute_match_summary(frames_df: pd.DataFrame, events_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate match-level tactical KPIs from frames and pass events."""
    n_frames = int(len(frames_df))
    valid_mask = frames_df["homography_valid"].astype(bool) if n_frames else pd.Series([], dtype=bool)
    n_valid = int(valid_mask.sum()) if n_frames else 0
    duration_min = (
        float(frames_df["timestamp_s"].max() / 60.0)
        if n_frames and "timestamp_s" in frames_df
        else 0.0
    )

    valid_pc = frames_df.loc[valid_mask] if n_valid else pd.DataFrame()
    t0_pc = float(valid_pc["team0_pc_pct"].mean()) if len(valid_pc) and valid_pc["team0_pc_pct"].notna().any() else 50.0
    t1_pc = float(100.0 - t0_pc)
    t0_att = float(valid_pc["team0_att_third_pct"].mean()) if len(valid_pc) and valid_pc["team0_att_third_pct"].notna().any() else 50.0
    t1_att = float(valid_pc["team1_att_third_pct"].mean()) if len(valid_pc) and valid_pc["team1_att_third_pct"].notna().any() else 50.0
    cuts = int(frames_df["is_camera_cut"].sum()) if n_frames and "is_camera_cut" in frames_df else 0

    n_events = int(len(events_df))
    n_comp = int((events_df["outcome"] == "completed").sum()) if n_events else 0
    n_int = int((events_df["outcome"] == "intercepted").sum()) if n_events else 0
    n_lb = int(events_df["actual_is_line_breaking"].sum()) if n_events else 0
    avg_risk = float(events_df["actual_interception_risk"].mean() * 100.0) if n_events else 0.0
    opt_rate = float(events_df["chose_top_option"].mean() * 100.0) if n_events else 0.0

    return {
        "analyzed_frames": n_frames,
        "valid_tactical_frames": n_valid,
        "valid_tactical_pct": round((n_valid / max(n_frames, 1)) * 100.0, 2),
        "duration_minutes": round(duration_min, 2),
        "camera_cuts_detected": cuts,
        "team0_mean_pitch_control_pct": round(t0_pc, 2),
        "team1_mean_pitch_control_pct": round(t1_pc, 2),
        "team0_attacking_third_pc_pct": round(t0_att, 2),
        "team1_attacking_third_pc_pct": round(t1_att, 2),
        "total_pass_events": n_events,
        "completed_passes": n_comp,
        "intercepted_passes": n_int,
        "pass_completion_pct": round((n_comp / max(n_events, 1)) * 100.0, 2),
        "line_breaking_passes": n_lb,
        "avg_actual_interception_risk_pct": round(avg_risk, 2),
        "chose_top_option_pct": round(opt_rate, 2),
    }
