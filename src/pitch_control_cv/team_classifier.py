"""Jersey-based team classification (CIELAB + grass-masking default, optional SigLIP)."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

import cv2
import numpy as np
from sklearn.cluster import KMeans

from .config import TeamClassifierConfig


def extract_torso_crop(frame_bgr: np.ndarray, xyxy: np.ndarray) -> np.ndarray:
    """Crop the upper-torso jersey region (y: 18%-52%, x: 22%-78%) of a player bbox."""
    h_img, w_img = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    bw = max(x2 - x1, 1.0)
    bh = max(y2 - y1, 1.0)

    tx1 = int(np.clip(x1 + 0.22 * bw, 0, w_img - 1))
    tx2 = int(np.clip(x1 + 0.78 * bw, tx1 + 1, w_img))
    ty1 = int(np.clip(y1 + 0.18 * bh, 0, h_img - 1))
    ty2 = int(np.clip(y1 + 0.52 * bh, ty1 + 1, h_img))
    return frame_bgr[ty1:ty2, tx1:tx2]


def torso_cielab_feature(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
    """Compute grass-masked median CIELAB color descriptor for a torso crop."""
    if crop_bgr.size == 0 or crop_bgr.shape[0] < 3 or crop_bgr.shape[1] < 3:
        return None

    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    # Mask out pitch grass greens and deep shadow/blown-out specular pixels
    is_grass = (hsv[:, :, 0] >= 30) & (hsv[:, :, 0] <= 92) & (hsv[:, :, 1] >= 40) & (hsv[:, :, 2] >= 35)
    valid = (~is_grass) & (hsv[:, :, 2] >= 25)

    lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pixels = lab[valid] if np.count_nonzero(valid) >= 8 else lab.reshape(-1, 3)
    if len(pixels) == 0:
        return None

    med = np.median(pixels, axis=0)
    # Down-weight luminance slightly so shadows don't split identical jerseys
    return np.array([0.55 * med[0], med[1], med[2]], dtype=np.float32)


class TorsoColorTeamClassifier:
    """Fast CPU-friendly CIELAB + grass-masking KMeans team classifier with track-ID voting."""

    def __init__(self, config: TeamClassifierConfig) -> None:
        self.config = config
        self._kmeans: Optional[KMeans] = None
        self._votes: dict[int, Counter[int]] = defaultdict(Counter)
        self._team_0_attacks_right: Optional[bool] = config.team_0_attacks_right
        self._team_x_samples: dict[int, list[float]] = {0: [], 1: []}

    @property
    def is_fitted(self) -> bool:
        return self._kmeans is not None

    def reset_votes(self) -> None:
        """Clear track-ID voting and attacking-direction buffers (e.g., on camera cut)."""
        self._votes.clear()
        self._team_x_samples = {0: [], 1: []}
        if self.config.team_0_attacks_right is None:
            self._team_0_attacks_right = None

    def fit(self, crops_bgr: list[np.ndarray]) -> bool:
        """Fit 2-cluster KMeans on grass-masked CIELAB torso descriptors."""
        feats = [f for c in crops_bgr if (f := torso_cielab_feature(c)) is not None]
        if len(feats) < 4:
            return False

        X = np.vstack(feats)
        km = KMeans(n_clusters=2, n_init=10, random_state=42)
        km.fit(X)
        # Canonicalize cluster ordering deterministically by (a*, b*, L*) so team 0/1 don't flip randomly
        order = np.lexsort((km.cluster_centers_[:, 0], km.cluster_centers_[:, 2], km.cluster_centers_[:, 1]))
        km.cluster_centers_ = km.cluster_centers_[order]
        self._kmeans = km
        return True

    def predict_raw(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Predict raw per-frame team IDs (0 or 1) without temporal voting."""
        if not crops_bgr:
            return np.array([], dtype=np.int32)
        if self._kmeans is None:
            self.fit(crops_bgr)
        if self._kmeans is None:
            return np.zeros(len(crops_bgr), dtype=np.int32)

        out = np.zeros(len(crops_bgr), dtype=np.int32)
        valid_feats = []
        valid_idxs = []
        for idx, crop in enumerate(crops_bgr):
            feat = torso_cielab_feature(crop)
            if feat is not None:
                valid_feats.append(feat)
                valid_idxs.append(idx)

        if valid_feats:
            preds = self._kmeans.predict(np.vstack(valid_feats))
            for idx, label in zip(valid_idxs, preds):
                out[idx] = int(label)
        return out

    def predict_with_voting(
        self,
        crops_bgr: list[np.ndarray],
        tracker_ids: Optional[np.ndarray],
    ) -> np.ndarray:
        """Predict team IDs and stabilize each player via cumulative track-ID majority vote."""
        raw = self.predict_raw(crops_bgr)
        if tracker_ids is None or len(tracker_ids) != len(raw):
            return raw

        stable = np.empty_like(raw)
        for i, (tid, lbl) in enumerate(zip(tracker_ids, raw)):
            tid_int = int(tid)
            self._votes[tid_int][int(lbl)] += 1
            stable[i] = self._votes[tid_int].most_common(1)[0][0]
        return stable

    def resolve_goalkeepers(
        self,
        gk_pitch_xy: np.ndarray,
        player_pitch_xy: np.ndarray,
        player_team_ids: np.ndarray,
        pitch_length: float = 105.0,
    ) -> np.ndarray:
        """Assign each goalkeeper to the team whose centroid is closer (or defending goal side)."""
        if len(gk_pitch_xy) == 0:
            return np.array([], dtype=np.int32)

        t0_mask = player_team_ids == 0
        t1_mask = player_team_ids == 1
        if np.any(t0_mask) and np.any(t1_mask):
            c0 = player_pitch_xy[t0_mask].mean(axis=0)
            c1 = player_pitch_xy[t1_mask].mean(axis=0)
            gk_teams = []
            for gxy in gk_pitch_xy:
                d0 = float(np.linalg.norm(gxy - c0))
                d1 = float(np.linalg.norm(gxy - c1))
                gk_teams.append(0 if d0 <= d1 else 1)
            return np.asarray(gk_teams, dtype=np.int32)

        # Fallback: left half -> team 0 if team 0 attacks right else team 1
        attacks_right = self.team_0_attacks_right
        return np.asarray(
            [
                (0 if (gxy[0] < pitch_length / 2.0) == attacks_right else 1)
                for gxy in gk_pitch_xy
            ],
            dtype=np.int32,
        )

    def update_attacking_direction(
        self,
        player_pitch_xy: np.ndarray,
        player_team_ids: np.ndarray,
    ) -> None:
        """Accumulate team x-centroids to auto-infer which team attacks left->right."""
        if self.config.team_0_attacks_right is not None:
            return
        for team_id in (0, 1):
            mask = player_team_ids == team_id
            if np.any(mask):
                self._team_x_samples[team_id].append(float(np.mean(player_pitch_xy[mask, 0])))

        if len(self._team_x_samples[0]) >= 3 and len(self._team_x_samples[1]) >= 3:
            mean_x0 = float(np.mean(self._team_x_samples[0]))
            mean_x1 = float(np.mean(self._team_x_samples[1]))
            # Team defending the left side (smaller average x) attacks right
            self._team_0_attacks_right = mean_x0 <= mean_x1

    @property
    def team_0_attacks_right(self) -> bool:
        if self.config.team_0_attacks_right is not None:
            return self.config.team_0_attacks_right
        if self._team_0_attacks_right is not None:
            return self._team_0_attacks_right
        return True

    def attacks_right(self, team_id: int) -> bool:
        return self.team_0_attacks_right if team_id == 0 else (not self.team_0_attacks_right)


class SigLIPTeamClassifier(TorsoColorTeamClassifier):
    """Optional Roboflow-style SigLIP + UMAP + KMeans team classifier (lazy imports)."""

    def __init__(self, config: TeamClassifierConfig, device: str = "cpu") -> None:
        super().__init__(config=config)
        import torch
        import umap
        from transformers import AutoProcessor, SiglipVisionModel

        self.device = device
        self._torch = torch
        model_path = "google/siglip-base-patch16-224"
        self._model = SiglipVisionModel.from_pretrained(model_path).to(device)
        self._processor = AutoProcessor.from_pretrained(model_path)
        self._reducer = umap.UMAP(n_components=3, random_state=42)

    def _embed(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        from PIL import Image

        pil_imgs = [
            Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            for c in crops_bgr
        ]
        inputs = self._processor(images=pil_imgs, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            outputs = self._model(**inputs)
            emb = outputs.last_hidden_state.mean(dim=1).cpu().numpy()
        return emb

    def fit(self, crops_bgr: list[np.ndarray]) -> bool:
        valid = [c for c in crops_bgr if c.size > 0]
        if len(valid) < 6:
            return False
        emb = self._embed(valid)
        proj = self._reducer.fit_transform(emb)
        self._kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit(proj)
        return True

    def predict_raw(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        if not crops_bgr:
            return np.array([], dtype=np.int32)
        if self._kmeans is None:
            self.fit(crops_bgr)
        if self._kmeans is None:
            return np.zeros(len(crops_bgr), dtype=np.int32)
        emb = self._embed(crops_bgr)
        proj = self._reducer.transform(emb)
        return self._kmeans.predict(proj).astype(np.int32)


def build_team_classifier(
    config: TeamClassifierConfig,
    device: str = "cpu",
) -> TorsoColorTeamClassifier:
    if config.backend == "siglip":
        return SigLIPTeamClassifier(config=config, device=device)
    return TorsoColorTeamClassifier(config=config)
