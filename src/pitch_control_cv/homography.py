"""Stabilized camera-to-pitch homography with RANSAC, cut gating, and EMA smoothing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import HomographyConfig
from .pitch_geometry import FifaPitchConfig


@dataclass
class HomographyResult:
    """Result of per-frame pitch calibration."""

    H_img_to_pitch: Optional[np.ndarray]   # (3, 3) float64
    H_pitch_to_img: Optional[np.ndarray]   # (3, 3) float64
    is_valid: bool
    is_camera_cut: bool
    num_keypoints: int
    num_inliers: int
    median_reproj_error_m: float
    used_cached_homography: bool = False


class PitchHomographyEstimator:
    """Estimates and temporally smooths pixel <-> FIFA meter homographies."""

    def __init__(self, config: HomographyConfig, pitch_config: FifaPitchConfig) -> None:
        self.config = config
        self.pitch_config = pitch_config
        self._pitch_vertices = pitch_config.vertices.astype(np.float64)
        self._H_smooth: Optional[np.ndarray] = None
        self._prev_hist: Optional[np.ndarray] = None
        self._bad_frame_streak: int = 0

    def reset(self) -> None:
        self._H_smooth = None
        self._bad_frame_streak = 0

    def _detect_camera_cut(self, frame_bgr: Optional[np.ndarray]) -> bool:
        """Detect hard broadcast camera cuts using HSV histogram Bhattacharyya distance."""
        if frame_bgr is None:
            return False
        small = cv2.resize(frame_bgr, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        is_cut = False
        if self._prev_hist is not None:
            dist = float(cv2.compareHist(self._prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
            is_cut = dist > self.config.cut_hist_threshold
        self._prev_hist = hist
        return is_cut

    @staticmethod
    def _is_well_conditioned(pts_pitch: np.ndarray) -> bool:
        """Reject collinear or tightly clustered keypoints that yield unstable warps."""
        if len(pts_pitch) < 4:
            return False
        centered = pts_pitch - pts_pitch.mean(axis=0, keepdims=True)
        _, svals, _ = np.linalg.svd(centered, full_matrices=False)
        if len(svals) < 2 or svals[0] < 3.0 or svals[1] < 1.5:
            return False
        return True

    @staticmethod
    def transform_points(points_xy: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Apply a 3x3 homography matrix to an (N, 2) array of points."""
        pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return np.empty((0, 2), dtype=np.float32)
        homog = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        warped = homog @ H.T
        w = np.where(np.abs(warped[:, 2:3]) < 1e-8, 1e-8, warped[:, 2:3])
        return (warped[:, :2] / w).astype(np.float32)

    @staticmethod
    def compute_visible_fov_polygon(
        H_img_to_pitch: np.ndarray,
        frame_width: int,
        frame_height: int,
        pitch_config: FifaPitchConfig,
    ) -> Optional[np.ndarray]:
        """Compute the convex polygon (N, 2) in FIFA meters of the pitch visible in the camera frame.

        Projects a dense grid of points on the pitch into image coordinates via ``H_pitch_to_img``
        and takes the convex hull of points that land inside ``[0, W) x [0, H)``.
        Using the inverse projection avoids perspective horizon blow-up at the top of the image.
        """
        try:
            H_p2i = np.linalg.inv(H_img_to_pitch)
        except np.linalg.LinAlgError:
            return None

        # Sample a 36x24 grid across the FIFA pitch (864 points, < 0.05 ms!)
        gx = np.linspace(0.0, pitch_config.length, 36, dtype=np.float64)
        gy = np.linspace(0.0, pitch_config.width, 24, dtype=np.float64)
        XX, YY = np.meshgrid(gx, gy)
        pitch_pts = np.column_stack([XX.ravel(), YY.ravel()])

        homog = np.hstack([pitch_pts, np.ones((len(pitch_pts), 1), dtype=np.float64)])
        proj = homog @ H_p2i.T
        w = proj[:, 2]
        valid_w = w > 1e-6
        if not np.any(valid_w):
            return None

        u = np.full(len(pitch_pts), -1.0, dtype=np.float64)
        v = np.full(len(pitch_pts), -1.0, dtype=np.float64)
        u[valid_w] = proj[valid_w, 0] / w[valid_w]
        v[valid_w] = proj[valid_w, 1] / w[valid_w]

        in_frame = (
            valid_w
            & (u >= 0.0)
            & (u <= float(frame_width))
            & (v >= 0.0)
            & (v <= float(frame_height))
        )
        vis_pts = pitch_pts[in_frame].astype(np.float32)
        if len(vis_pts) < 4:
            return None

        hull = cv2.convexHull(vis_pts.reshape(-1, 1, 2))
        if hull is None or len(hull) < 3:
            return None
        return hull.reshape(-1, 2).astype(np.float32)

    def update(
        self,
        keypoints_xy: np.ndarray,
        keypoints_conf: np.ndarray,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> HomographyResult:
        """Compute, validate, and temporally smooth the camera-to-pitch homography."""
        is_cut = self._detect_camera_cut(frame_bgr)
        if is_cut:
            self.reset()

        kp_xy = np.asarray(keypoints_xy, dtype=np.float64).reshape(-1, 2)
        kp_conf = np.asarray(keypoints_conf, dtype=np.float64).reshape(-1)
        n = min(len(kp_xy), len(self._pitch_vertices))
        kp_xy = kp_xy[:n]
        kp_conf = kp_conf[:n]

        valid_mask = (
            (kp_conf >= self.config.keypoint_confidence)
            & (kp_xy[:, 0] > 1.0)
            & (kp_xy[:, 1] > 1.0)
        )
        num_kp = int(np.count_nonzero(valid_mask))

        if num_kp < self.config.min_keypoints:
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp)

        src = kp_xy[valid_mask]
        dst = self._pitch_vertices[:n][valid_mask]

        if not self._is_well_conditioned(dst):
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp)

        H, inlier_mask = cv2.findHomography(
            src,
            dst,
            method=cv2.RANSAC,
            ransacReprojThreshold=self.config.ransac_reproj_threshold_m,
        )
        if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-8:
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp)

        H = H / H[2, 2]
        inliers = inlier_mask.ravel().astype(bool) if inlier_mask is not None else np.ones(num_kp, dtype=bool)
        num_inliers = int(np.count_nonzero(inliers))
        if num_inliers < self.config.min_keypoints:
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp)

        # Evaluate median reprojection error in meters on inliers
        proj = self.transform_points(src[inliers], H)
        errors = np.linalg.norm(proj - dst[inliers], axis=1)
        median_err = float(np.median(errors))
        if median_err > self.config.max_median_reproj_error_m:
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp, err=median_err)

        # Verify invertibility & sanity against sudden unphysical jump
        try:
            H_inv = np.linalg.inv(H)
            if not np.all(np.isfinite(H_inv)):
                return self._fallback_result(is_cut=is_cut, num_kp=num_kp, err=median_err)
        except np.linalg.LinAlgError:
            return self._fallback_result(is_cut=is_cut, num_kp=num_kp, err=median_err)

        if self._H_smooth is not None and not is_cut:
            # Check center-of-keypoints displacement to catch undetected cuts
            center_px = src[inliers].mean(axis=0, keepdims=True)
            prev_m = self.transform_points(center_px, self._H_smooth)[0]
            curr_m = self.transform_points(center_px, H)[0]
            jump_m = float(np.linalg.norm(curr_m - prev_m))
            if jump_m > self.config.max_homography_jump_m:
                is_cut = True
                self._H_smooth = H.copy()
            else:
                alpha = self.config.ema_alpha
                self._H_smooth = (1.0 - alpha) * self._H_smooth + alpha * H
                self._H_smooth /= self._H_smooth[2, 2]
        else:
            self._H_smooth = H.copy()

        self._bad_frame_streak = 0
        H_out = self._H_smooth.copy()
        H_inv_out = np.linalg.inv(H_out)
        return HomographyResult(
            H_img_to_pitch=H_out,
            H_pitch_to_img=H_inv_out,
            is_valid=True,
            is_camera_cut=is_cut,
            num_keypoints=num_kp,
            num_inliers=num_inliers,
            median_reproj_error_m=median_err,
            used_cached_homography=False,
        )

    def _fallback_result(
        self,
        is_cut: bool,
        num_kp: int,
        err: float = float("nan"),
    ) -> HomographyResult:
        """Coast briefly on the previous smoothed homography for <= 5 bad frames, else mark invalid."""
        self._bad_frame_streak += 1
        if self._H_smooth is not None and not is_cut and self._bad_frame_streak <= 5:
            H_out = self._H_smooth.copy()
            return HomographyResult(
                H_img_to_pitch=H_out,
                H_pitch_to_img=np.linalg.inv(H_out),
                is_valid=True,
                is_camera_cut=False,
                num_keypoints=num_kp,
                num_inliers=0,
                median_reproj_error_m=err,
                used_cached_homography=True,
            )
        return HomographyResult(
            H_img_to_pitch=None,
            H_pitch_to_img=None,
            is_valid=False,
            is_camera_cut=is_cut,
            num_keypoints=num_kp,
            num_inliers=0,
            median_reproj_error_m=err,
            used_cached_homography=False,
        )
