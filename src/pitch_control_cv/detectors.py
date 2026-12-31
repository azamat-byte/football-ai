"""Unified object & 32-keypoint pitch detectors (Roboflow API + local Ultralytics YOLO)."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

import cv2
import numpy as np
import supervision as sv

from .config import DetectorConfig
from .pitch_geometry import FifaPitchConfig

# Standard Roboflow football-players-detection class IDs
BALL_CLASS_ID = 0
GOALKEEPER_CLASS_ID = 1
PLAYER_CLASS_ID = 2
REFEREE_CLASS_ID = 3

CLASS_NAME_TO_ID = {
    "ball": BALL_CLASS_ID,
    "goalkeeper": GOALKEEPER_CLASS_ID,
    "gk": GOALKEEPER_CLASS_ID,
    "player": PLAYER_CLASS_ID,
    "referee": REFEREE_CLASS_ID,
    "ref": REFEREE_CLASS_ID,
}


@dataclass
class FrameDetections:
    """Standardized per-frame output from any detector backend."""

    detections: sv.Detections          # All players, GKs, referees, and ball boxes
    keypoints_xy: np.ndarray           # (32, 2) float32 pixel coords (0,0 if missing)
    keypoints_conf: np.ndarray         # (32,) float32 confidence scores in [0, 1]
    raw_metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def empty(cls) -> "FrameDetections":
        return cls(
            detections=sv.Detections.empty(),
            keypoints_xy=np.zeros((32, 2), dtype=np.float32),
            keypoints_conf=np.zeros((32,), dtype=np.float32),
        )


class BaseDetector(Protocol):
    """Protocol implemented by Roboflow API, Ultralytics, and Synthetic detectors."""

    def detect_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        ...


def _normalize_detections(
    xyxy: np.ndarray,
    confidence: np.ndarray,
    class_id: np.ndarray,
    player_conf: float,
    ball_conf: float,
    nms_iou: float,
) -> sv.Detections:
    """Build a filtered sv.Detections object with separate ball vs. person thresholds."""
    if len(xyxy) == 0:
        return sv.Detections.empty()

    xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
    confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    class_id = np.asarray(class_id, dtype=np.int32).reshape(-1)

    is_ball = class_id == BALL_CLASS_ID
    keep = np.where(is_ball, confidence >= ball_conf, confidence >= player_conf)
    if not np.any(keep):
        return sv.Detections.empty()

    det = sv.Detections(
        xyxy=xyxy[keep],
        confidence=confidence[keep],
        class_id=class_id[keep],
    )
    return det.with_nms(threshold=nms_iou, class_agnostic=False)


class RoboflowAPIDetector:
    """Calls Roboflow Serverless Inference API with optional local JSON disk caching."""

    def __init__(self, config: DetectorConfig, pitch_config: FifaPitchConfig) -> None:
        if not config.roboflow_api_key:
            raise ValueError(
                "ROBOFLOW_API_KEY is required for backend='roboflow_api'. "
                "Set it in .env or pass --player-weights/--pitch-weights for local YOLO."
            )
        from inference_sdk import InferenceConfiguration, InferenceHTTPClient

        self.config = config
        self.pitch_config = pitch_config
        self._label_to_idx = pitch_config.label_to_index()
        self.client = InferenceHTTPClient(
            api_url=config.roboflow_api_url,
            api_key=config.roboflow_api_key,
        )
        try:
            self.client.configure(InferenceConfiguration(api_key_transport="header"))
        except Exception:
            pass
        self.cache_dir = Path(config.cache_dir)
        if config.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _cache_key(self, frame_bgr: np.ndarray, model_id: str) -> Path:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        digest = hashlib.sha256(buf.tobytes() if ok else frame_bgr.tobytes()).hexdigest()[:16]
        safe_model = model_id.replace("/", "_").replace(":", "_")
        return self.cache_dir / f"{safe_model}_{digest}.json"

    def _infer_cached(self, frame_bgr: np.ndarray, model_id: str) -> dict[str, Any]:
        cache_path = self._cache_key(frame_bgr, model_id)
        if self.config.use_cache and cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8"))

        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            cv2.imwrite(tmp_path, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            result = self.client.infer(tmp_path, model_id=model_id)
        finally:
            Path(tmp_path).unlink(missing_ok=True)

        if self.config.use_cache:
            cache_path.write_text(json.dumps(result), encoding="utf-8")
        return result

    def _parse_object_predictions(self, result: dict[str, Any]) -> sv.Detections:
        preds = result.get("predictions", [])
        xyxy_list, conf_list, cls_list = [], [], []
        for p in preds:
            cname = str(p.get("class", "")).lower().strip()
            if cname in CLASS_NAME_TO_ID:
                cid = CLASS_NAME_TO_ID[cname]
            else:
                cid = int(p.get("class_id", PLAYER_CLASS_ID))
            cx, cy = float(p["x"]), float(p["y"])
            w, h = float(p["width"]), float(p["height"])
            xyxy_list.append([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0])
            conf_list.append(float(p.get("confidence", 0.0)))
            cls_list.append(cid)

        return _normalize_detections(
            xyxy=np.asarray(xyxy_list, dtype=np.float32) if xyxy_list else np.empty((0, 4)),
            confidence=np.asarray(conf_list, dtype=np.float32),
            class_id=np.asarray(cls_list, dtype=np.int32),
            player_conf=self.config.player_confidence,
            ball_conf=self.config.ball_confidence,
            nms_iou=self.config.nms_iou,
        )

    def _parse_pitch_keypoints(self, result: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        kp_xy = np.zeros((32, 2), dtype=np.float32)
        kp_conf = np.zeros((32,), dtype=np.float32)
        preds = result.get("predictions", [])
        if not preds:
            return kp_xy, kp_conf

        # Pick highest-confidence pitch prediction if multiple are returned
        best_pred = max(preds, key=lambda p: float(p.get("confidence", 0.0)))
        keypoints = best_pred.get("keypoints", [])
        for seq_idx, kp in enumerate(keypoints):
            x = float(kp.get("x", 0.0))
            y = float(kp.get("y", 0.0))
            c = float(kp.get("confidence", 0.0))
            label = str(kp.get("class_name", kp.get("class", ""))).strip()
            if label in self._label_to_idx:
                idx = self._label_to_idx[label]
            elif "class_id" in kp and 0 <= int(kp["class_id"]) < 32:
                idx = int(kp["class_id"])
            elif seq_idx < 32:
                idx = seq_idx
            else:
                continue
            if c > kp_conf[idx]:
                kp_xy[idx] = (x, y)
                kp_conf[idx] = c
        return kp_xy, kp_conf

    def detect_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        obj_res = self._infer_cached(frame_bgr, self.config.player_model_id)
        pitch_res = self._infer_cached(frame_bgr, self.config.pitch_model_id)

        detections = self._parse_object_predictions(obj_res)
        kp_xy, kp_conf = self._parse_pitch_keypoints(pitch_res)
        return FrameDetections(
            detections=detections,
            keypoints_xy=kp_xy,
            keypoints_conf=kp_conf,
        )


class UltralyticsDetector:
    """Runs local YOLO .pt weights (supports optional dedicated ball-detection model)."""

    def __init__(self, config: DetectorConfig, pitch_config: FifaPitchConfig) -> None:
        from ultralytics import YOLO

        if not config.player_weights_path or not config.pitch_weights_path:
            raise ValueError(
                "UltralyticsDetector requires both player_weights_path and pitch_weights_path."
            )
        self.config = config
        self.pitch_config = pitch_config
        self.player_model = YOLO(config.player_weights_path)
        self.pitch_model = YOLO(config.pitch_weights_path)
        self.ball_model = (
            YOLO(config.ball_weights_path) if config.ball_weights_path else None
        )
        self._use_half = bool(config.half and str(config.device).startswith("cuda"))
        self._last_ball_px: Optional[tuple[float, float]] = None
        self._ball_miss_streak: int = 0
        self._ball_slicer: Optional[sv.InferenceSlicer] = None
        if self.ball_model is not None:
            def _slice_cb(patch: np.ndarray) -> sv.Detections:
                res = self.ball_model(
                    patch,
                    imgsz=640,
                    conf=self.config.ball_confidence,
                    device=self.config.device,
                    half=self._use_half,
                    verbose=False,
                )[0]
                return sv.Detections.from_ultralytics(res)

            self._ball_slicer = sv.InferenceSlicer(
                callback=_slice_cb,
                slice_wh=(640, 640),
                overlap_wh=(100, 100),
            )

    def _parse_ultralytics_keypoints(self, k_res: Any) -> tuple[np.ndarray, np.ndarray]:
        kp_xy = np.zeros((32, 2), dtype=np.float32)
        kp_conf = np.zeros((32,), dtype=np.float32)
        if k_res.keypoints is not None and len(k_res.keypoints.xy) > 0:
            raw_xy = k_res.keypoints.xy[0].cpu().numpy()
            n = min(32, len(raw_xy))
            kp_xy[:n] = raw_xy[:n]
            if k_res.keypoints.conf is not None and len(k_res.keypoints.conf) > 0:
                raw_conf = k_res.keypoints.conf[0].cpu().numpy()
                kp_conf[:n] = raw_conf[:n]
            else:
                valid = (kp_xy[:, 0] > 1.0) & (kp_xy[:, 1] > 1.0)
                kp_conf[valid] = 1.0
        return kp_xy, kp_conf

    def _detect_pitch_keypoints(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the 32-keypoint pitch pose model on a single frame."""
        k_res = self.pitch_model(
            frame_bgr,
            device=self.config.device,
            half=self._use_half,
            verbose=False,
        )[0]
        return self._parse_ultralytics_keypoints(k_res)

    def _detect_ball_batched_tiles(self, frame_bgr: np.ndarray) -> sv.Detections:
        """Full-frame 640x640 tiled ball acquisition executed in ONE GPU batch (~4x faster)."""
        assert self.ball_model is not None
        h_img, w_img = frame_bgr.shape[:2]
        step = 540  # 640 tile with 100px overlap
        xs = list(range(0, max(w_img - 640, 0) + 1, step))
        if not xs or xs[-1] + 640 < w_img:
            xs.append(max(w_img - 640, 0))
        ys = list(range(0, max(h_img - 640, 0) + 1, step))
        if not ys or ys[-1] + 640 < h_img:
            ys.append(max(h_img - 640, 0))

        patches = []
        offsets = []
        for y0 in ys:
            for x0 in xs:
                patches.append(frame_bgr[y0 : min(y0 + 640, h_img), x0 : min(x0 + 640, w_img)])
                offsets.append((x0, y0))

        results = self.ball_model(
            patches,
            imgsz=640,
            conf=self.config.ball_confidence,
            device=self.config.device,
            half=self._use_half,
            verbose=False,
        )
        xyxy_list, conf_list = [], []
        for res, (x0, y0) in zip(results, offsets):
            det = sv.Detections.from_ultralytics(res)
            if len(det) > 0:
                xyxy_list.append(det.xyxy + np.array([x0, y0, x0, y0], dtype=np.float32))
                conf_list.append(det.confidence)

        if not xyxy_list:
            return sv.Detections.empty()

        merged = sv.Detections(
            xyxy=np.vstack(xyxy_list),
            confidence=np.concatenate(conf_list),
            class_id=np.full(sum(len(c) for c in conf_list), BALL_CLASS_ID, dtype=np.int32),
        )
        return merged.with_nms(threshold=0.5, class_agnostic=True)

    def _detect_ball_tiled(self, frame_bgr: np.ndarray) -> sv.Detections:
        """Detect small ball via fast 640x640 ROI crop; tolerates brief occlusions before full tiling."""
        assert self.ball_model is not None
        h_img, w_img = frame_bgr.shape[:2]

        # Fast path: single 640x640 full-res crop around previous ball position
        if self._last_ball_px is not None:
            cx, cy = self._last_ball_px
            x0 = int(np.clip(cx - 320, 0, max(w_img - 640, 0)))
            y0 = int(np.clip(cy - 320, 0, max(h_img - 640, 0)))
            patch = frame_bgr[y0 : min(y0 + 640, h_img), x0 : min(x0 + 640, w_img)]
            res = self.ball_model(
                patch,
                imgsz=640,
                conf=self.config.ball_confidence,
                device=self.config.device,
                half=self._use_half,
                verbose=False,
            )[0]
            b_det = sv.Detections.from_ultralytics(res)
            if len(b_det) > 0:
                b_det.xyxy = b_det.xyxy + np.array([x0, y0, x0, y0], dtype=np.float32)
                best_i = int(np.argmax(b_det.confidence))
                bx1, by1, bx2, by2 = b_det.xyxy[best_i]
                self._last_ball_px = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
                self._ball_miss_streak = 0
                return b_det

            # Don't stall on a 1-3 frame occlusion; let Kalman coast before running full-frame tiles
            self._ball_miss_streak += 1
            if self._ball_miss_streak < 4:
                return sv.Detections.empty()

        # Full-frame batched acquisition (only on startup or every 4th consecutive miss)
        if self._ball_miss_streak > 0 and (self._ball_miss_streak % 4 != 0):
            self._ball_miss_streak += 1
            return sv.Detections.empty()

        b_det = self._detect_ball_batched_tiles(frame_bgr)
        if len(b_det) > 0:
            best_i = int(np.argmax(b_det.confidence))
            bx1, by1, bx2, by2 = b_det.xyxy[best_i]
            self._last_ball_px = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
            self._ball_miss_streak = 0
        else:
            self._last_ball_px = None
            self._ball_miss_streak += 1
        return b_det

    def reset_ball_roi(self) -> None:
        self._last_ball_px = None
        self._ball_miss_streak = 0

    def detect_batch(
        self,
        frames_bgr: list[np.ndarray],
        frame_idxs: list[int],
        run_pitch_mask: Optional[list[bool]] = None,
    ) -> list[FrameDetections]:
        """Run GPU-batched FP16 pitch, player, and ROI-ball inference across a batch of keyframes."""
        n = len(frames_bgr)
        if n == 0:
            return []

        if run_pitch_mask is None:
            run_pitch_mask = [True] * n

        kp_xys = [np.zeros((32, 2), dtype=np.float32) for _ in range(n)]
        kp_confs = [np.zeros((32,), dtype=np.float32) for _ in range(n)]
        skip_flags = [False] * n

        # 1. Batched pitch 32-keypoint inference (only on pitch keyframes!)
        pitch_idxs = [i for i, flag in enumerate(run_pitch_mask) if flag]
        if pitch_idxs:
            pitch_imgs = [frames_bgr[i] for i in pitch_idxs]
            k_results = self.pitch_model(
                pitch_imgs,
                device=self.config.device,
                half=self._use_half,
                verbose=False,
            )
            for idx, k_res in zip(pitch_idxs, k_results):
                kxy, kconf = self._parse_ultralytics_keypoints(k_res)
                kp_xys[idx] = kxy
                kp_confs[idx] = kconf
                if self.config.pitch_first_gating:
                    valid_kps = int(
                        np.count_nonzero(
                            (kconf >= self.config.keypoint_confidence)
                            & (kxy[:, 0] > 1.0)
                            & (kxy[:, 1] > 1.0)
                        )
                    )
                    if valid_kps < self.config.pitch_gate_min_keypoints:
                        skip_flags[idx] = True

        # Propagate close-up skip across frames immediately following a failed pitch keyframe
        if self.config.pitch_first_gating:
            in_skip = False
            for i in range(n):
                if run_pitch_mask[i]:
                    in_skip = skip_flags[i]
                elif in_skip:
                    skip_flags[i] = True

        # 2. Batched player/GK/referee detection across all active keyframes
        active_idxs = [i for i, sk in enumerate(skip_flags) if not sk]
        player_dets: dict[int, sv.Detections] = {}
        if active_idxs:
            p_imgs = [frames_bgr[i] for i in active_idxs]
            p_results = self.player_model(
                p_imgs,
                imgsz=self.config.imgsz,
                conf=min(self.config.player_confidence, self.config.ball_confidence),
                device=self.config.device,
                half=self._use_half,
                verbose=False,
            )
            for idx, p_res in zip(active_idxs, p_results):
                player_dets[idx] = sv.Detections.from_ultralytics(p_res)

        # 3. GPU mini-batched ROI ball detection across active keyframes (~2.5x faster than batch=1!)
        ball_dets: dict[int, sv.Detections] = {}
        if self.ball_model is not None and active_idxs:
            roi_group_size = 4
            pos = 0
            while pos < len(active_idxs):
                idx = active_idxs[pos]
                if self._last_ball_px is not None:
                    # Crop a 640x640 ROI around last ball pos for up to 4 consecutive keyframes at once
                    group_idxs = active_idxs[pos : pos + roi_group_size]
                    cx, cy = self._last_ball_px
                    patches = []
                    offsets = []
                    for gi in group_idxs:
                        f_img = frames_bgr[gi]
                        h_i, w_i = f_img.shape[:2]
                        x0 = int(np.clip(cx - 320, 0, max(w_i - 640, 0)))
                        y0 = int(np.clip(cy - 320, 0, max(h_i - 640, 0)))
                        patches.append(f_img[y0 : min(y0 + 640, h_i), x0 : min(x0 + 640, w_i)])
                        offsets.append((x0, y0))

                    b_results = self.ball_model(
                        patches,
                        imgsz=640,
                        conf=self.config.ball_confidence,
                        device=self.config.device,
                        half=self._use_half,
                        verbose=False,
                    )
                    any_hit = False
                    for gi, b_res, (x0, y0) in zip(group_idxs, b_results, offsets):
                        bd = sv.Detections.from_ultralytics(b_res)
                        if len(bd) > 0:
                            bd.xyxy = bd.xyxy + np.array([x0, y0, x0, y0], dtype=np.float32)
                            best_i = int(np.argmax(bd.confidence))
                            bx1, by1, bx2, by2 = bd.xyxy[best_i]
                            self._last_ball_px = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
                            self._ball_miss_streak = 0
                            any_hit = True
                            ball_dets[gi] = bd
                        else:
                            self._ball_miss_streak += 1
                            ball_dets[gi] = sv.Detections.empty()

                    if not any_hit and self._ball_miss_streak >= 4:
                        # Re-acquire on the last frame of the missed mini-batch via batched full-frame tiles
                        last_gi = group_idxs[-1]
                        bd_full = self._detect_ball_batched_tiles(frames_bgr[last_gi])
                        if len(bd_full) > 0:
                            best_i = int(np.argmax(bd_full.confidence))
                            bx1, by1, bx2, by2 = bd_full.xyxy[best_i]
                            self._last_ball_px = (0.5 * (bx1 + bx2), 0.5 * (by1 + by2))
                            self._ball_miss_streak = 0
                            ball_dets[last_gi] = bd_full
                        else:
                            self._last_ball_px = None
                    pos += len(group_idxs)
                else:
                    # Uninitialized: acquire on this keyframe via batched full-frame tiles
                    bd = self._detect_ball_tiled(frames_bgr[idx])
                    ball_dets[idx] = bd
                    pos += 1

        outputs: list[FrameDetections] = []
        for i in range(n):
            if skip_flags[i]:
                self.reset_ball_roi()
                outputs.append(
                    FrameDetections(
                        detections=sv.Detections.empty(),
                        keypoints_xy=kp_xys[i],
                        keypoints_conf=kp_confs[i],
                        raw_metadata={"skipped_non_tactical": True},
                    )
                )
                continue

            p_det = player_dets.get(i, sv.Detections.empty())
            xyxy_parts = [p_det.xyxy] if len(p_det) else []
            conf_parts = [p_det.confidence] if len(p_det) else []
            cls_parts = [p_det.class_id] if len(p_det) else []

            b_det = ball_dets.get(i, sv.Detections.empty())
            if len(b_det):
                xyxy_parts.append(b_det.xyxy)
                conf_parts.append(b_det.confidence)
                cls_parts.append(np.full(len(b_det), BALL_CLASS_ID, dtype=np.int32))

            if xyxy_parts:
                detections = _normalize_detections(
                    xyxy=np.vstack(xyxy_parts),
                    confidence=np.concatenate(conf_parts),
                    class_id=np.concatenate(cls_parts),
                    player_conf=self.config.player_confidence,
                    ball_conf=self.config.ball_confidence,
                    nms_iou=self.config.nms_iou,
                )
            else:
                detections = sv.Detections.empty()

            outputs.append(
                FrameDetections(
                    detections=detections,
                    keypoints_xy=kp_xys[i],
                    keypoints_conf=kp_confs[i],
                )
            )
        return outputs

    def detect_frame(self, frame_bgr: np.ndarray, frame_idx: int) -> FrameDetections:
        # 1. Run 32-keypoint pitch detector first so close-ups/replays can short-circuit
        kp_xy, kp_conf = self._detect_pitch_keypoints(frame_bgr)
        if self.config.pitch_first_gating:
            valid_kps = int(
                np.count_nonzero(
                    (kp_conf >= self.config.keypoint_confidence)
                    & (kp_xy[:, 0] > 1.0)
                    & (kp_xy[:, 1] > 1.0)
                )
            )
            if valid_kps < self.config.pitch_gate_min_keypoints:
                self._last_ball_px = None
                return FrameDetections(
                    detections=sv.Detections.empty(),
                    keypoints_xy=kp_xy,
                    keypoints_conf=kp_conf,
                    raw_metadata={"skipped_non_tactical": True},
                )

        # 2. Players, GKs, referees (and ball if no dedicated ball model)
        p_res = self.player_model(
            frame_bgr,
            imgsz=self.config.imgsz,
            conf=min(self.config.player_confidence, self.config.ball_confidence),
            device=self.config.device,
            half=self._use_half,
            verbose=False,
        )[0]
        p_det = sv.Detections.from_ultralytics(p_res)

        xyxy_parts = [p_det.xyxy] if len(p_det) else []
        conf_parts = [p_det.confidence] if len(p_det) else []
        cls_parts = [p_det.class_id] if len(p_det) else []

        # 3. Optional dedicated small-ball detector (ROI + InferenceSlicer from roboflow/sports)
        if self.ball_model is not None:
            b_det = self._detect_ball_tiled(frame_bgr)
            if len(b_det):
                xyxy_parts.append(b_det.xyxy)
                conf_parts.append(b_det.confidence)
                cls_parts.append(np.full(len(b_det), BALL_CLASS_ID, dtype=np.int32))

        if xyxy_parts:
            detections = _normalize_detections(
                xyxy=np.vstack(xyxy_parts),
                confidence=np.concatenate(conf_parts),
                class_id=np.concatenate(cls_parts),
                player_conf=self.config.player_confidence,
                ball_conf=self.config.ball_confidence,
                nms_iou=self.config.nms_iou,
            )
        else:
            detections = sv.Detections.empty()

        return FrameDetections(
            detections=detections,
            keypoints_xy=kp_xy,
            keypoints_conf=kp_conf,
        )


def build_detector(
    config: DetectorConfig,
    pitch_config: FifaPitchConfig,
) -> BaseDetector:
    """Factory creating the configured detector backend."""
    if config.backend == "roboflow_api":
        return RoboflowAPIDetector(config=config, pitch_config=pitch_config)
    if config.backend == "ultralytics":
        return UltralyticsDetector(config=config, pitch_config=pitch_config)
    raise ValueError(f"Unsupported detector backend: {config.backend}")
