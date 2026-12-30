"""Interactive Streamlit Frame Inspector for Football CV Pitch Control & Passing Lanes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from pitch_control_cv.config import PhysicsConfig
from pitch_control_cv.kinematics import PlayerKinematics
from pitch_control_cv.passing_lanes import evaluate_passing_options
from pitch_control_cv.pitch_control import compute_pitch_control
from pitch_control_cv.pitch_geometry import get_pitch_config

st.set_page_config(
    page_title="Football CV — Pitch Control & Passing Lanes",
    page_icon="⚽",
    layout="wide",
)


def _discover_runs() -> list[Path]:
    outputs_root = ROOT / "outputs"
    if not outputs_root.exists():
        return []
    return sorted(
        [p for p in outputs_root.iterdir() if p.is_dir() and (p / "frames.parquet").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


@st.cache_data(show_spinner=False)
def _load_run(run_dir_str: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    run_dir = Path(run_dir_str)
    frames = pd.read_parquet(run_dir / "frames.parquet")
    tracks = pd.read_parquet(run_dir / "tracks.parquet")
    options = pd.read_parquet(run_dir / "pass_options.parquet")
    events = pd.read_parquet(run_dir / "pass_events.parquet")
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return frames, tracks, options, events, meta


def _risk_hex(risk: float) -> str:
    if risk < 0.25:
        return "#4ADE80"
    if risk < 0.55:
        return "#FBBF24"
    return "#F87171"


def main() -> None:
    st.title("⚽ Football CV — Tactical Pitch Control & Passing-Lane Inspector")
    st.caption("Pure-physics Spearman Pitch Control + dynamic corridor interception risk + line-breaking pass valuation")

    runs = _discover_runs()
    default_dir = str(runs[0]) if runs else str(ROOT / "outputs" / "demo_synthetic")

    with st.sidebar:
        st.header("Run Selection")
        if runs:
            selected_run = st.selectbox(
                "Analyzed Run",
                options=[str(r) for r in runs],
                format_func=lambda s: Path(s).name,
            )
        else:
            selected_run = st.text_input("Run directory", value=default_dir)

        st.divider()
        st.header("Live Physics Parameters")
        st.caption("Adjust sliders to recompute Pitch Control & passing-lane risks on the current frame.")
        v_max = st.slider("Player Max Speed (m/s)", 4.0, 9.5, 6.5, 0.25)
        t_react = st.slider("Reaction Time (s)", 0.30, 1.20, 0.70, 0.05)
        v_ball = st.slider("Pass Ball Speed (m/s)", 9.0, 24.0, 15.0, 0.5)
        sigma = st.slider("Intercept Uncertainty σ (s)", 0.20, 0.90, 0.45, 0.05)
        top_k = st.slider("Top-K Passing Lanes Shown", 1, 6, 3, 1)

    run_path = Path(selected_run)
    if not (run_path / "frames.parquet").exists():
        st.warning(
            f"No analyzed run found at `{run_path}`. "
            "Run `python scripts/generate_demo.py` or `python scripts/run_analysis.py --video <clip.mp4>` first."
        )
        return

    frames_df, tracks_df, _, events_df, meta = _load_run(str(run_path))
    pitch_cfg = get_pitch_config(meta.get("pitch_preset", "fifa"))
    t0_right = bool(meta.get("team_0_attacks_right", True))

    available_frames = frames_df["frame_idx"].astype(int).tolist()
    if not available_frames:
        st.warning("This run has zero analyzed frames.")
        return

    frame_to_pos = {f: idx for idx, f in enumerate(available_frames)}
    if "selected_frame_pos" not in st.session_state or st.session_state.get("active_run") != str(run_path):
        st.session_state["selected_frame_pos"] = 0
        st.session_state["active_run"] = str(run_path)

    # Quick jump controls for detected pass events (scales cleanly to 90-min matches!)
    if len(events_df) > 0:
        st.subheader("Jump to Detected Pass Event")
        jc1, jc2, jc3 = st.columns([1.0, 2.2, 0.8])
        lb_only = jc1.checkbox("Line-breaking only", value=False)
        filtered_ev = events_df[events_df["actual_is_line_breaking"].astype(bool)] if lb_only else events_df
        if len(filtered_ev) > 0:
            ev_labels = {}
            for _, ev in filtered_ev.iterrows():
                rf = int(ev["release_frame"])
                lb = " [LINE-BREAKING]" if ev.get("actual_is_line_breaking", False) else ""
                ev_labels[
                    f"Pass #{int(ev['event_id'])}: #{int(ev['passer_id'])}→#{int(ev['receiver_id'])} ({ev['outcome']}{lb}) @ frame {rf}"
                ] = rf
            chosen_lbl = jc2.selectbox("Select pass event", options=list(ev_labels.keys()), label_visibility="collapsed")
            if jc3.button("Jump to frame", use_container_width=True):
                target_f = ev_labels[chosen_lbl]
                # Snap to nearest analyzed frame index (handles strided 5 FPS runs cleanly)
                nearest_pos = int(np.argmin(np.abs(np.array(available_frames) - target_f)))
                st.session_state["selected_frame_pos"] = nearest_pos
        else:
            jc2.caption("No line-breaking passes detected in this clip.")

    frame_pos = st.slider(
        "Timeline Scrubber (supports both full 25 FPS clips and strided 5 FPS full matches)",
        min_value=0,
        max_value=len(available_frames) - 1,
        value=int(np.clip(st.session_state["selected_frame_pos"], 0, len(available_frames) - 1)),
    )
    st.session_state["selected_frame_pos"] = frame_pos
    frame_idx = available_frames[frame_pos]

    frow = frames_df.iloc[frame_pos]
    ftracks = tracks_df[tracks_df["frame_idx"] == frame_idx]
    ts_s = float(frow["timestamp_s"])
    clock_str = f"{int(ts_s // 60):02d}:{ts_s % 60:04.1f}"

    # Reconstruct PlayerKinematics for live physics recomputation
    players: list[PlayerKinematics] = []
    for _, r in ftracks.iterrows():
        players.append(
            PlayerKinematics(
                tracker_id=int(r["tracker_id"]),
                class_id=int(r["class_id"]),
                team_id=int(r["team_id"]),
                x=float(r["x"]),
                y=float(r["y"]),
                vx=float(r["vx"]),
                vy=float(r["vy"]),
                speed=float(r["speed"]),
                bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
                foot_px=(0.0, 0.0),
            )
        )

    ball_pos = (
        np.array([float(frow["ball_x"]), float(frow["ball_y"])], dtype=np.float32)
        if pd.notna(frow["ball_x"]) and pd.notna(frow["ball_y"])
        else None
    )

    live_phys = PhysicsConfig(
        max_player_speed_mps=v_max,
        reaction_time_s=t_react,
        ball_pass_speed_mps=v_ball,
        tti_sigma_s=sigma,
        top_k_lanes=top_k,
    )

    pc = compute_pitch_control(
        players=players,
        ball_pos=ball_pos,
        pitch_config=pitch_cfg,
        physics_config=live_phys,
        team_0_attacks_right=t0_right,
    )

    carrier_id = int(frow["carrier_id"]) if pd.notna(frow["carrier_id"]) else None
    carrier = next((p for p in players if p.tracker_id == carrier_id), None)
    options = []
    if carrier is not None and carrier.team_id in (0, 1):
        attacks_right = t0_right if carrier.team_id == 0 else (not t0_right)
        options = evaluate_passing_options(
            passer=carrier,
            players=players,
            pitch_control=pc,
            pitch_config=pitch_cfg,
            physics_config=live_phys,
            attacks_right=attacks_right,
        )

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Team A Pitch Control", f"{pc.team0_control_pct:.1f}%")
    k2.metric("Team A Att. Third PC", f"{pc.team0_att_third_pct:.1f}%")
    k3.metric("Ball Carrier", f"#{carrier_id}" if carrier_id is not None else "In flight")
    if options:
        best = options[0]
        k4.metric("Best Option", f"→ #{best.receiver_id}", f"{best.completion_prob*100:.0f}% open")
        k5.metric("Opponents Bypassed", f"{best.opponents_bypassed}", "Line-Breaking" if best.is_line_breaking else "Standard")
    else:
        k4.metric("Best Option", "—")
        k5.metric("Pass Events", f"{len(events_df)}")

    # Main 2-column layout: 2D Pitch Control Plot + Live Passing-Options Table
    col_plot, col_table = st.columns([1.45, 1.0])

    with col_plot:
        fig, ax = plt.subplots(figsize=(10.5, 6.6), dpi=130)
        fig.patch.set_facecolor("#0F172A")
        ax.set_facecolor("#16231F")
        L, W = pitch_cfg.length, pitch_cfg.width

        ax.imshow(
            pc.ppcf_team0,
            extent=(0.0, L, W, 0.0),
            origin="upper",
            cmap="coolwarm_r",
            vmin=0.0,
            vmax=1.0,
            alpha=0.58,
            interpolation="bicubic",
            zorder=1,
        )
        verts = pitch_cfg.vertices
        for i_s, i_e in pitch_cfg.edges:
            p1, p2 = verts[i_s - 1], verts[i_e - 1]
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#E2E8F0", lw=1.2, alpha=0.85, zorder=2)
        ax.add_patch(Circle((L / 2.0, W / 2.0), pitch_cfg.centre_circle_radius, fill=False, edgecolor="#E2E8F0", lw=1.2, zorder=2))

        for opt in reversed(options[:top_k]):
            col = _risk_hex(opt.interception_risk)
            lw = 2.8 if opt.rank == 1 else 1.8
            ls = "-" if opt.rank == 1 else "--"
            ax.annotate(
                "",
                xy=opt.receiver_xy,
                xytext=opt.passer_xy,
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=col, lw=lw, ls=ls),
                zorder=4,
            )
            mx = 0.5 * (opt.passer_xy[0] + opt.receiver_xy[0])
            my = 0.5 * (opt.passer_xy[1] + opt.receiver_xy[1])
            tag = f"#{opt.rank} {opt.completion_prob*100:.0f}%" + (" LB" if opt.is_line_breaking else "")
            ax.text(
                mx, my, tag, color="#F8FAFC", fontsize=8, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", edgecolor=col, alpha=0.88),
                zorder=6,
            )

        for p in players:
            col = "#38BDF8" if p.team_id == 0 else ("#F87171" if p.team_id == 1 else "#FACC15")
            if p.speed > 0.4 and p.team_id in (0, 1):
                ax.arrow(p.x, p.y, p.vx * 0.65, p.vy * 0.65, head_width=0.7, head_length=0.9, fc="#E2E8F0", ec="#E2E8F0", alpha=0.75, zorder=4)
            ax.scatter([p.x], [p.y], s=180, c=col, edgecolors="#FFFFFF" if p.tracker_id == carrier_id else "#0F172A", linewidths=1.8, zorder=5)
            ax.text(p.x, p.y, str(p.tracker_id), color="#0F172A", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=6)

        if ball_pos is not None:
            ax.scatter([ball_pos[0]], [ball_pos[1]], s=80, c="#FFFFFF", edgecolors="#0F172A", linewidths=1.6, zorder=7)

        ax.set_xlim(-2.0, L + 2.0)
        ax.set_ylim(W + 2.0, -2.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            f"Match Clock {clock_str} (Frame {frame_idx}) — Live Spearman Pitch Control",
            color="#F8FAFC", fontsize=11.5, fontweight="bold",
        )
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_table:
        st.subheader("Live Passing Options (Ranked)")
        if options:
            opt_table = pd.DataFrame(
                [
                    {
                        "Rank": o.rank,
                        "Target": f"#{o.receiver_id}",
                        "Dist (m)": round(o.pass_distance_m, 1),
                        "Open %": round(o.completion_prob * 100.0, 1),
                        "Risk %": round(o.interception_risk * 100.0, 1),
                        "Target PC": round(o.target_pitch_control * 100.0, 1),
                        "Bypassed": o.opponents_bypassed,
                        "Line-Break": "Yes" if o.is_line_breaking else "No",
                        "Score": round(o.pass_score, 3),
                    }
                    for o in options
                ]
            )
            st.dataframe(opt_table, use_container_width=True, hide_index=True)
        else:
            st.info("No confirmed ball carrier on this frame (ball in flight or undetected).")

        st.subheader("Pitch Control Timeline")
        tl = frames_df[["timestamp_s", "team0_pc_pct"]].dropna().set_index("timestamp_s")
        if len(tl) > 0:
            st.line_chart(tl, height=210)

    # Bottom tabs: Full-Match Report + Pass Events Summary + Video Preview
    tab_rep, tab_ev, tab_vid = st.tabs([
        "Full-Match Tactical Report",
        "Detected Pass Events (Actual vs Optimal)",
        "Annotated Video",
    ])
    with tab_rep:
        rep_png = run_path / "match_report.png"
        sum_json = run_path / "match_summary.json"
        if rep_png.exists():
            st.image(str(rep_png), use_container_width=True)
        if sum_json.exists():
            st.json(json.loads(sum_json.read_text(encoding="utf-8")))
        if not rep_png.exists() and not sum_json.exists():
            st.info("Run in `--streaming` or `--full-match` mode to generate a match-level report (`match_report.png` & `match_summary.json`).")

    with tab_ev:
        if len(events_df) > 0:
            st.dataframe(events_df, use_container_width=True, hide_index=True)
        else:
            st.info("No discrete pass events were detected in this clip.")

    with tab_vid:
        hl_path = run_path / "highlights.mp4"
        vid_path = run_path / "annotated.mp4"
        if hl_path.exists():
            st.subheader("Tactical Highlights Reel (`highlights.mp4`)")
            st.video(str(hl_path))
        if vid_path.exists():
            st.subheader("Full Annotated Video (`annotated.mp4`)")
            st.video(str(vid_path))
        if not hl_path.exists() and not vid_path.exists():
            st.info("No `highlights.mp4` or `annotated.mp4` found in this run directory (re-run without `--no-video`).")


if __name__ == "__main__":
    main()
