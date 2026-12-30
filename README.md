# Football CV: Tactical Pitch Control & Passing-Lane Analyzer

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Open 60s Demo in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azamat-byte/football-ai/blob/main/notebooks/run_on_colab_gpu.ipynb)
[![Full 90-Min Match Colab](https://img.shields.io/badge/Colab-Full%2090--Min%20Match-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/azamat-byte/football-ai/blob/main/notebooks/run_full_match_colab.ipynb)

A pure-physics football computer vision & tactical analytics engine built on Roboflow's open-source football models (**player/goalkeeper/referee/ball detection** + **32-keypoint pitch calibration**).

Going beyond standard object tracking and static Voronoi diagrams, this project computes:
1. **Stabilized True-FIFA Camera-to-Pitch Homography** (`105.0 m × 68.0 m`) with RANSAC outlier rejection, automatic bad-frame/camera-cut gating, and EMA temporal smoothing.
2. **Velocity-Aware Player & Ball Kinematics** via ByteTrack + rolling metric velocity estimation (`m/s`) and an **ROI-accelerated tiled small-ball detector + 2D Kalman tracker** that catches 11 px broadcast balls and bridges occlusions.
3. **Spearman (2018) Physics-Based Pitch Control** vectorized on a `50 × 32` grid (`< 5 ms/frame` on CPU) using unconditionally stable exponential ODE steps and bilinear surface sampling.
4. **Dynamic Passing-Lane & Line-Breaking Analyzer** scoring every visible teammate via corridor interception physics (ball travel time vs. velocity-adjusted defender time-to-intercept), opponents bypassed, line-breaking flags, and pure-geometry progression gain.
5. **Possession & Actual-vs-Optimal Pass Event Detection** snapshotting pass-release frames and comparing the chosen pass against the `#1` ranked open passing option.
6. **Interactive Streamlit Frame Inspector** with live physics sliders (`v_max`, `t_react`, `v_pass`, `σ`), jump-to-pass-event buttons, and Pitch Control timelines.

---

## Visual Results (Real 1080p Broadcast Footage)

### Broadcast Overlay + Live 2D Spearman Pitch Control Radar
![Broadcast Composite Overlay](figures/01_broadcast_pitch_control_frame18.png)

### Line-Breaking Pass Detection & Actual-vs-Optimal Valuation (60s Colab T4 Run)
Across a 60-second (`1,500`-frame, `1080p`) stitched two-match broadcast run on Google Colab T4 (`100.0%` valid homography), the pipeline detected the exact match cut at frame `750`, automatically re-clustered the new kits, and logged `34,583` tracked player states, `7,774` scored passing lanes, and `20` pass events (including `2` line-breaking passes):

![Line-Breaking Pass Event #6](figures/02_line_breaking_pass_event06.png)

### Automatic Camera-Cut Reset & Kit Re-Warmup (Second Half, Frame 1246)
![Post-Cut Second Half Composite](figures/03_post_cut_second_half_frame1246.png)

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
pip install -e .
```

### 2. Run Unit & End-to-End Tests
```bash
pytest -v
```

### 3. Generate the Offline Synthetic Tactical Demo (No API Key Needed)
```bash
python scripts/generate_demo.py --output-dir outputs/demo_synthetic
```
This produces `annotated.mp4`, `frames.parquet`, `tracks.parquet`, `pass_options.parquet`, `pass_events.parquet`, and pass-event freeze-frame PNGs.

### 4. Launch the Interactive Streamlit Frame Inspector
```bash
streamlit run app/streamlit_app.py
```

---

## Running on Real Broadcast Football Clips

### Option A: Roboflow Serverless Inference API (Cached Locally)
1. Copy `.env.example` to `.env` and set `ROBOFLOW_API_KEY=...`.
2. Download a sample broadcast clip from `roboflow/sports`:
   ```bash
   python scripts/download_assets.py --clip 0bfacc_0.mp4
   ```
3. Run the pipeline:
   ```bash
   python scripts/run_analysis.py --video data/0bfacc_0.mp4 --output-dir outputs/clip_0bfacc --max-frames 150
   ```
   *(API responses are cached under `.cache/inference/` so reruns never re-bill credits.)*

### Option B: Local Pretrained YOLO `.pt` Weights (`roboflow/sports`)
1. Download the official pretrained player, pitch, and dedicated ball weights + a sample clip:
   ```bash
   python scripts/download_assets.py --weights --clip 0bfacc_0.mp4
   ```
2. Run locally with Ultralytics YOLO:
   ```bash
   python scripts/run_analysis.py ^
     --video data/0bfacc_0.mp4 ^
     --player-weights weights/football-player-detection.pt ^
     --pitch-weights weights/football-pitch-detection.pt ^
     --ball-weights weights/football-ball-detection.pt ^
     --output-dir outputs/clip_0bfacc_local
   ```

### Option C: Full 90-Minute Match Streaming Mode (Colab GPU / Constant RAM)
For full-length 90-minute broadcast matches (`~135,000` frames @ 25 FPS), use the `--full-match` preset (or launch [`notebooks/run_full_match_colab.ipynb`](notebooks/run_full_match_colab.ipynb)):
- **Constant O(1) RAM** single-pass streaming (no full-video buffering)
- **`--sample-fps 5`** (`5×` speedup with auto-scaled velocity windows, ball gating & flight-time scramble filtering)
- **`--half`** (`FP16` CUDA inference) + **`--pitch-first`** (skips player & ball detection on non-wide-angle close-ups/replays)
- **Crash-safe Parquet checkpoints (`--checkpoint-every 2500 --resume`)** + **`match_report.png`**, compact 640p H.264 **`annotated.mp4`**, and auto-cut **`highlights.mp4`** tactical reel around key/line-breaking pass events

```bash
python scripts/run_analysis.py \
  --video /path/to/match_90min.mp4 \
  --player-weights weights/football-player-detection.pt \
  --pitch-weights weights/football-pitch-detection.pt \
  --ball-weights weights/football-ball-detection.pt \
  --full-match --device cuda --sample-fps 5 --resume \
  --output-dir outputs/match_90min
```

---

## Repository Structure
```text
football-cv-pitch-control/
├── src/pitch_control_cv/
│   ├── config.py             # Pydantic configs for detector, homography, physics & render
│   ├── pitch_geometry.py     # True FIFA 105x68m 32-keypoint geometry (Roboflow-aligned)
│   ├── detectors.py          # Roboflow Serverless API (cached) + Ultralytics YOLO backend
│   ├── tracker.py            # ByteTrack player tracker + 2D Kalman ball tracker
│   ├── team_classifier.py    # Fast CIELAB + grass-masking KMeans + track voting (+ optional SigLIP)
│   ├── homography.py         # RANSAC homography + cut/bad-frame gating + EMA smoothing
│   ├── kinematics.py         # Rolling metric velocity estimation (m/s) + speed clamping
│   ├── pitch_control.py      # Vectorized Spearman (2018) Potential Pitch Control Field
│   ├── passing_lanes.py      # Corridor interception physics, line-breaking & pass ranking
│   ├── possession_events.py  # Hysteresis ball carrier & actual-vs-optimal pass events
│   ├── renderer.py           # Broadcast + 2D Pitch Control radar video & freeze-frame PNGs
│   ├── io_export.py          # Parquet telemetry & run metadata exporter
│   ├── simulator.py          # 11v11 synthetic tactical buildup + broadcast camera simulator
│   └── pipeline.py           # End-to-end streaming orchestrator
├── scripts/
│   ├── run_analysis.py       # Main CLI for real clips & synthetic mode
│   ├── generate_demo.py      # One-command offline demo generator
│   └── download_assets.py    # Downloads roboflow/sports weights & sample clips
├── app/
│   └── streamlit_app.py      # Interactive Frame Inspector with live physics sliders
└── tests/
    ├── test_homography.py
    ├── test_physics.py
    └── test_pipeline_e2e.py
```
