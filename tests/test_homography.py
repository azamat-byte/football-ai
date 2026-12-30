"""Unit tests for 32-keypoint FIFA geometry, RANSAC homography, and cut gating."""

from __future__ import annotations

import cv2
import numpy as np

from pitch_control_cv.config import HomographyConfig
from pitch_control_cv.homography import PitchHomographyEstimator
from pitch_control_cv.pitch_geometry import FifaPitchConfig


def _make_perspective_homography(pitch: FifaPitchConfig) -> tuple[np.ndarray, np.ndarray]:
    src_pitch = np.array(
        [[15.0, 0.0], [90.0, 0.0], [90.0, pitch.width], [15.0, pitch.width]],
        dtype=np.float64,
    )
    dst_img = np.array(
        [[140.0, 70.0], [820.0, 70.0], [940.0, 490.0], [20.0, 490.0]],
        dtype=np.float64,
    )
    H_p2i, _ = cv2.findHomography(src_pitch, dst_img)
    H_i2p = np.linalg.inv(H_p2i)
    H_i2p /= H_i2p[2, 2]
    return H_i2p, H_p2i


def test_fifa_pitch_32_vertices_and_symmetry() -> None:
    pitch = FifaPitchConfig()
    verts = pitch.vertices
    assert verts.shape == (32, 2)
    assert len(pitch.roboflow_labels) == 32

    # Corner symmetry
    assert np.allclose(verts[0], [0.0, 0.0])
    assert np.allclose(verts[5], [0.0, 68.0])
    assert np.allclose(verts[24], [105.0, 0.0])
    assert np.allclose(verts[29], [105.0, 68.0])

    # Center circle horizontal extrema (#31 and #32 -> indices 30 and 31)
    assert np.allclose(verts[30], [52.5 - 9.15, 34.0])
    assert np.allclose(verts[31], [52.5 + 9.15, 34.0])

    # Exact penalty-arc intersection on 18-yard line: sqrt(9.15^2 - 5.5^2) ~= 7.312m
    expected_arc = np.sqrt(9.15 ** 2 - (16.5 - 11.0) ** 2)
    assert np.isclose(verts[10, 1], 34.0 - expected_arc, atol=1e-3)
    assert np.isclose(verts[11, 1], 34.0 + expected_arc, atol=1e-3)


def test_homography_recovery_accuracy() -> None:
    pitch = FifaPitchConfig()
    H_i2p_gt, H_p2i_gt = _make_perspective_homography(pitch)
    est = PitchHomographyEstimator(HomographyConfig(), pitch)

    # Project all 32 vertices into image pixels & keep those inside a 960x540 frame
    kp_px = PitchHomographyEstimator.transform_points(pitch.vertices, H_p2i_gt)
    kp_conf = np.where(
        (kp_px[:, 0] > 5) & (kp_px[:, 0] < 955) & (kp_px[:, 1] > 5) & (kp_px[:, 1] < 535),
        0.95,
        0.0,
    ).astype(np.float32)

    res = est.update(kp_px, kp_conf)
    assert res.is_valid
    assert res.num_inliers >= 10
    assert res.median_reproj_error_m < 0.15

    # Verify arbitrary midfield test points map back accurately (< 0.15 m)
    test_pts_m = np.array([[52.5, 34.0], [35.0, 20.0], [72.0, 48.0]], dtype=np.float32)
    test_pts_px = PitchHomographyEstimator.transform_points(test_pts_m, H_p2i_gt)
    recovered_m = PitchHomographyEstimator.transform_points(test_pts_px, res.H_img_to_pitch)
    err = np.linalg.norm(recovered_m - test_pts_m, axis=1).mean()
    assert err < 0.15


def test_bad_frame_gating_and_cut_reset() -> None:
    pitch = FifaPitchConfig()
    _, H_p2i_gt = _make_perspective_homography(pitch)
    est = PitchHomographyEstimator(HomographyConfig(), pitch)

    # 1. Fewer than 4 keypoints -> invalid
    kp_empty = np.zeros((32, 2), dtype=np.float32)
    conf_empty = np.zeros((32,), dtype=np.float32)
    res_bad = est.update(kp_empty, conf_empty)
    assert not res_bad.is_valid

    # 2. Valid green frame followed by sudden solid red frame -> camera cut detected!
    green_frame = np.full((180, 320, 3), (45, 130, 55), dtype=np.uint8)
    red_frame = np.full((180, 320, 3), (30, 30, 220), dtype=np.uint8)
    kp_px = PitchHomographyEstimator.transform_points(pitch.vertices, H_p2i_gt)
    kp_conf = np.where(
        (kp_px[:, 0] > 5) & (kp_px[:, 0] < 955) & (kp_px[:, 1] > 5) & (kp_px[:, 1] < 535),
        0.95,
        0.0,
    ).astype(np.float32)

    r1 = est.update(kp_px, kp_conf, frame_bgr=green_frame)
    assert r1.is_valid and not r1.is_camera_cut

    r2 = est.update(kp_empty, conf_empty, frame_bgr=red_frame)
    assert r2.is_camera_cut
    assert not r2.is_valid
