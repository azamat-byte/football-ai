"""True FIFA 105x68m pitch geometry aligned with Roboflow's 32-keypoint pitch schema."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class FifaPitchConfig:
    """Standard FIFA pitch dimensions in meters mapped to Roboflow's 32 keypoint indices.

    Keypoint indices 0..31 match ``roboflow/sports`` ``SoccerPitchConfiguration.vertices``
    so predictions from ``football-field-detection-f07vi/14`` or
    ``football-pitch-detection.pt`` map directly into metric FIFA coordinates.
    """

    length: float = 105.0             # [m] x-axis: 0 (left goal line) -> 105 (right goal line)
    width: float = 68.0               # [m] y-axis: 0 (top touchline) -> 68 (bottom touchline)
    penalty_box_length: float = 16.5  # [m]
    penalty_box_width: float = 40.32  # [m]
    goal_box_length: float = 5.5      # [m]
    goal_box_width: float = 18.32     # [m]
    centre_circle_radius: float = 9.15  # [m]
    penalty_spot_distance: float = 11.0 # [m]
    goal_width: float = 7.32          # [m]
    use_exact_penalty_arc: bool = True

    @classmethod
    def roboflow_compat(cls) -> "FifaPitchConfig":
        """Match Roboflow's 120x70m scaled geometry (converted from cm to meters)."""
        return cls(
            length=120.0,
            width=70.0,
            penalty_box_length=20.15,
            penalty_box_width=41.0,
            goal_box_length=5.5,
            goal_box_width=18.32,
            centre_circle_radius=9.15,
            penalty_spot_distance=11.0,
            use_exact_penalty_arc=False,
        )

    @property
    def penalty_arc_half_span(self) -> float:
        """Half-width along y where the penalty arc intersects the 18-yard line."""
        if not self.use_exact_penalty_arc:
            return self.goal_box_width / 2.0
        dx = self.penalty_box_length - self.penalty_spot_distance
        r_sq = self.centre_circle_radius ** 2 - dx ** 2
        if r_sq <= 0:
            return self.goal_box_width / 2.0
        return math.sqrt(r_sq)

    @property
    def vertices(self) -> np.ndarray:
        """Return (32, 2) float32 array of metric (x, y) pitch landmarks in Roboflow order."""
        L = self.length
        W = self.width
        PBL = self.penalty_box_length
        PBW = self.penalty_box_width
        GBL = self.goal_box_length
        GBW = self.goal_box_width
        R = self.centre_circle_radius
        PSD = self.penalty_spot_distance
        ARC = self.penalty_arc_half_span

        pts = [
            # Column 1: left goal line (x = 0) — vertices 1..6 (indices 0..5)
            (0.0, 0.0),
            (0.0, (W - PBW) / 2.0),
            (0.0, (W - GBW) / 2.0),
            (0.0, (W + GBW) / 2.0),
            (0.0, (W + PBW) / 2.0),
            (0.0, W),
            # Column 2: left 6-yard box edge — vertices 7..8 (indices 6..7)
            (GBL, (W - GBW) / 2.0),
            (GBL, (W + GBW) / 2.0),
            # Column 3: left penalty spot — vertex 9 (index 8)
            (PSD, W / 2.0),
            # Column 4: left 18-yard box edge — vertices 10..13 (indices 9..12)
            (PBL, (W - PBW) / 2.0),
            (PBL, W / 2.0 - ARC),
            (PBL, W / 2.0 + ARC),
            (PBL, (W + PBW) / 2.0),
            # Column 5: halfway line — vertices 14..17 (indices 13..16)
            (L / 2.0, 0.0),
            (L / 2.0, W / 2.0 - R),
            (L / 2.0, W / 2.0 + R),
            (L / 2.0, W),
            # Column 6: right 18-yard box edge — vertices 18..21 (indices 17..20)
            (L - PBL, (W - PBW) / 2.0),
            (L - PBL, W / 2.0 - ARC),
            (L - PBL, W / 2.0 + ARC),
            (L - PBL, (W + PBW) / 2.0),
            # Column 7: right penalty spot — vertex 22 (index 21)
            (L - PSD, W / 2.0),
            # Column 8: right 6-yard box edge — vertices 23..24 (indices 22..23)
            (L - GBL, (W - GBW) / 2.0),
            (L - GBL, (W + GBW) / 2.0),
            # Column 9: right goal line (x = L) — vertices 25..30 (indices 24..29)
            (L, 0.0),
            (L, (W - PBW) / 2.0),
            (L, (W - GBW) / 2.0),
            (L, (W + GBW) / 2.0),
            (L, (W + PBW) / 2.0),
            (L, W),
            # Center circle horizontal extrema — vertices 31..32 (indices 30..31)
            (L / 2.0 - R, W / 2.0),
            (L / 2.0 + R, W / 2.0),
        ]
        return np.asarray(pts, dtype=np.float32)

    # 1-indexed edge pairs matching roboflow/sports SoccerPitchConfiguration.edges
    edges: tuple[tuple[int, int], ...] = field(
        default=(
            (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
            (7, 8),
            (10, 11), (11, 12), (12, 13),
            (14, 15), (15, 16), (16, 17),
            (18, 19), (19, 20), (20, 21),
            (23, 24),
            (25, 26), (26, 27), (27, 28), (28, 29), (29, 30),
            (1, 14), (2, 10), (3, 7), (4, 8), (5, 13), (6, 17),
            (14, 25), (18, 26), (23, 27), (24, 28), (21, 29), (17, 30),
        )
    )

    # Roboflow Universe keypoint class-name labels for indices 0..31
    roboflow_labels: tuple[str, ...] = field(
        default=(
            "01", "02", "03", "04", "05", "06", "07", "08", "09", "10",
            "11", "12", "13", "15", "16", "17", "18", "20", "21", "22",
            "23", "24", "25", "26", "27", "28", "29", "30", "31", "32",
            "14", "19",
        )
    )

    def label_to_index(self) -> dict[str, int]:
        """Map Roboflow keypoint label string (e.g. '14') to vertex array index (0..31)."""
        return {label: idx for idx, label in enumerate(self.roboflow_labels)}

    def goal_center(self, attacks_right: bool) -> np.ndarray:
        """Return (x, y) center of the target opponent goal."""
        return np.array(
            [self.length if attacks_right else 0.0, self.width / 2.0],
            dtype=np.float32,
        )

    def is_inside(self, xy: np.ndarray, margin: float = 2.0) -> np.ndarray:
        """Boolean mask for points within pitch bounds (+ optional touchline margin)."""
        xy = np.atleast_2d(xy)
        return (
            (xy[:, 0] >= -margin)
            & (xy[:, 0] <= self.length + margin)
            & (xy[:, 1] >= -margin)
            & (xy[:, 1] <= self.width + margin)
        )


def get_pitch_config(preset: str = "fifa") -> FifaPitchConfig:
    """Factory returning the requested pitch configuration preset."""
    if preset == "roboflow_compat":
        return FifaPitchConfig.roboflow_compat()
    return FifaPitchConfig()
