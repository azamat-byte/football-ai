"""Configuration models for the Football CV Pitch Control & Passing-Lane pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load local .env if present (never fail if missing)
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env", override=False)


class DetectorConfig(BaseModel):
    """Settings for object detection and 32-keypoint pitch detection."""

    backend: Literal["roboflow_api", "ultralytics", "synthetic"] = "roboflow_api"
    roboflow_api_key: Optional[str] = Field(
        default_factory=lambda: os.getenv("ROBOFLOW_API_KEY")
    )
    roboflow_api_url: str = "https://serverless.roboflow.com"
    player_model_id: str = Field(
        default_factory=lambda: os.getenv(
            "ROBOFLOW_PLAYER_MODEL_ID", "football-players-detection-3zvbc/11"
        )
    )
    pitch_model_id: str = Field(
        default_factory=lambda: os.getenv(
            "ROBOFLOW_PITCH_MODEL_ID", "football-field-detection-f07vi/14"
        )
    )
    player_weights_path: Optional[str] = None
    pitch_weights_path: Optional[str] = None
    ball_weights_path: Optional[str] = None
    device: str = "cpu"
    half: bool = False
    batch_size: int = 8
    pitch_first_gating: bool = False
    pitch_gate_min_keypoints: int = 4
    imgsz: int = 960
    player_confidence: float = 0.30
    ball_confidence: float = 0.20
    keypoint_confidence: float = 0.50
    nms_iou: float = 0.50
    cache_dir: str = ".cache/inference"
    use_cache: bool = True


class HomographyConfig(BaseModel):
    """Settings for camera-to-pitch calibration, cut gating, and temporal smoothing."""

    min_keypoints: int = 4
    keypoint_confidence: float = 0.50
    ransac_reproj_threshold_m: float = 3.0
    max_median_reproj_error_m: float = 2.5
    ema_alpha: float = 0.35
    cut_hist_threshold: float = 0.30
    max_homography_jump_m: float = 12.0
    pitch_preset: Literal["fifa", "roboflow_compat"] = "fifa"


class KinematicsConfig(BaseModel):
    """Settings for metric velocity estimation and ball Kalman tracking."""

    velocity_window_frames: int = 7
    velocity_ema_alpha: float = 0.40
    max_player_speed_mps: float = 11.5
    ball_max_occlusion_frames: int = 12
    ball_gate_distance_m: float = 10.0


class TeamClassifierConfig(BaseModel):
    """Settings for jersey-based team clustering."""

    backend: Literal["color", "siglip"] = "color"
    warmup_stride: int = 15
    max_warmup_frames: int = 30
    team_0_attacks_right: Optional[bool] = None  # None = auto-infer from GK/centroids


class PhysicsConfig(BaseModel):
    """Pure-physics parameters for Spearman Pitch Control and passing-lane analysis."""

    # Spearman (2018) PPCF grid & kinematics
    grid_x: int = 50
    grid_y: int = 32
    reaction_time_s: float = 0.70
    max_player_speed_mps: float = 6.50
    ball_pass_speed_mps: float = 15.0
    tti_sigma_s: float = 0.45
    lambda_att: float = 4.30
    lambda_def: float = 4.30
    integration_dt_s: float = 0.04
    max_integration_time_s: float = 5.0
    convergence_tol: float = 0.01

    # Passing-lane corridor & line-breaking geometry
    lane_sample_points: int = 15
    corridor_half_width_m: float = 8.0
    line_cluster_depth_m: float = 6.0
    min_pass_distance_m: float = 5.0
    max_pass_distance_m: float = 55.0

    # Possession & pass-event state machine
    possession_radius_m: float = 2.4
    possession_hysteresis_frames: int = 3
    min_pass_flight_s: float = 0.20
    top_k_lanes: int = 3


class RenderConfig(BaseModel):
    """Settings for broadcast overlay and 2D Pitch Control radar rendering."""

    radar_width: int = 560
    radar_height: int = 364
    layout: Literal["side_by_side", "pip"] = "side_by_side"
    show_pitch_grid: bool = False
    show_velocity_arrows: bool = True
    show_passing_lanes: bool = True
    show_ball_trail: bool = True
    team_0_color_bgr: tuple[int, int, int] = (235, 132, 38)   # Electric Blue (BGR)
    team_1_color_bgr: tuple[int, int, int] = (75, 85, 239)    # Coral Red (BGR)
    referee_color_bgr: tuple[int, int, int] = (50, 215, 250)  # Gold/Yellow (BGR)
    save_video: bool = True
    save_highlights: bool = False
    video_max_height: Optional[int] = None   # e.g. 640 or 720 for compact fast MP4
    show_fov_mask: bool = True               # dim Pitch Control outside visible broadcast camera FOV
    highlight_pre_s: float = 2.5
    highlight_post_s: float = 2.0
    max_highlight_clips: int = 20
    highlight_min_distance_m: float = 16.0   # high-signal highlight threshold for non-LB passes
    transcode_h264: bool = True              # auto-transcode/encode web H.264 (NVENC or libx264)
    save_freeze_frames: bool = True
    max_freeze_frames: Optional[int] = 40


class PipelineConfig(BaseModel):
    """Top-level configuration aggregating all pipeline stages."""

    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    homography: HomographyConfig = Field(default_factory=HomographyConfig)
    kinematics: KinematicsConfig = Field(default_factory=KinematicsConfig)
    team_classifier: TeamClassifierConfig = Field(default_factory=TeamClassifierConfig)
    physics: PhysicsConfig = Field(default_factory=PhysicsConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)
