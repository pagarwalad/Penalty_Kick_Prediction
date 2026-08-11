"""Turn per-frame pose detections into the fixed-width sequences the LSTM consumes.

Reconstructed from the method section of the COMP4471 report. Each frame becomes
`34 * n_players + 2` values: 17 COCO keypoints as (x, y) per player, plus the ball
centre. Coordinates are re-centred on the ball (falling back to the players'
centroid) and scaled by frame size, so the model sees relative geometry rather
than where the action happened to sit in the broadcast frame.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_KEYPOINTS = 17          # COCO pose format
COORDS_PER_PLAYER = N_KEYPOINTS * 2
BALL_DIMS = 2


@dataclass(frozen=True)
class FeatureConfig:
    n_players: int = 2        # the report tracks 2-3 players near the ball; 2 is typical
    sequence_length: int = 25 # 1 s at 25 fps broadcast rate

    @property
    def frame_dim(self) -> int:
        return self.n_players * COORDS_PER_PLAYER + BALL_DIMS


def select_players(players: np.ndarray, ball_xy: np.ndarray | None, n_players: int) -> np.ndarray:
    """Keep the `n_players` closest to the ball, zero-padding when too few are detected.

    players: (P, 17, 2). Returns (n_players, 17, 2) ordered by distance to the ball.
    """
    out = np.zeros((n_players, N_KEYPOINTS, 2), dtype=np.float32)
    if players.size == 0:
        return out

    if ball_xy is not None:
        anchor = ball_xy
    else:
        # no ball this frame — fall back to the centroid of everyone visible
        visible = players.reshape(-1, 2)
        visible = visible[np.any(visible != 0, axis=1)]
        anchor = visible.mean(axis=0) if visible.size else np.zeros(2, dtype=np.float32)

    centres = np.array([p[np.any(p != 0, axis=1)].mean(axis=0) if np.any(p) else np.full(2, np.inf)
                        for p in players], dtype=np.float32)
    order = np.argsort(np.linalg.norm(centres - anchor, axis=1))
    keep = players[order[:n_players]]
    out[:len(keep)] = keep
    return out


def normalise(coords: np.ndarray, ball_xy: np.ndarray | None,
              frame_size: tuple[int, int]) -> np.ndarray:
    """Re-centre on the ball (or player centroid) and scale to frame dimensions.

    Zero entries mark missing keypoints and are left at zero so the model can
    distinguish "not detected" from "detected at the origin".
    """
    w, h = frame_size
    scale = np.array([w, h], dtype=np.float32)

    present = np.any(coords != 0, axis=-1)
    if ball_xy is not None:
        origin = ball_xy
    elif present.any():
        origin = coords[present].mean(axis=0)
    else:
        origin = np.zeros(2, dtype=np.float32)

    shifted = np.zeros_like(coords, dtype=np.float32)
    shifted[present] = (coords[present] - origin) / scale
    return shifted


def build_frame_vector(players: np.ndarray, ball_xy: np.ndarray | None,
                       frame_size: tuple[int, int], cfg: FeatureConfig) -> np.ndarray:
    """One frame -> a flat vector of length cfg.frame_dim."""
    chosen = select_players(players, ball_xy, cfg.n_players)
    chosen = normalise(chosen, ball_xy, frame_size)

    w, h = frame_size
    if ball_xy is not None:
        ball = np.zeros(2, dtype=np.float32)   # ball is the origin after re-centring
    else:
        ball = np.array([-1.0, -1.0], dtype=np.float32)  # sentinel: ball not detected

    return np.concatenate([chosen.reshape(-1), ball]).astype(np.float32)


def build_sequence(frames: list[dict], frame_size: tuple[int, int],
                   cfg: FeatureConfig) -> np.ndarray:
    """A clip's frames -> (sequence_length, frame_dim), padded or truncated.

    Each element of `frames` is {"players": (P,17,2), "ball": (2,) or None}.
    Short clips are zero-padded at the end; long clips are centre-cropped so the
    moment of contact stays in view.
    """
    vectors = [build_frame_vector(f["players"], f.get("ball"), frame_size, cfg)
               for f in frames]

    T = cfg.sequence_length
    seq = np.zeros((T, cfg.frame_dim), dtype=np.float32)
    if not vectors:
        return seq

    arr = np.stack(vectors)
    if len(arr) >= T:
        start = (len(arr) - T) // 2
        seq[:] = arr[start:start + T]
    else:
        seq[:len(arr)] = arr
    return seq


def horizontal_flip(seq: np.ndarray, cfg: FeatureConfig) -> np.ndarray:
    """Mirror a sequence left-right — the augmentation the report used for rare classes.

    Coordinates are ball-relative, so mirroring is a sign flip on x. Missing
    keypoints (exact zeros) must stay zero.
    """
    out = seq.copy()
    xs = np.arange(0, cfg.n_players * COORDS_PER_PLAYER, 2)
    present = out[:, xs] != 0
    out[:, xs] = np.where(present, -out[:, xs], 0.0)
    return out
