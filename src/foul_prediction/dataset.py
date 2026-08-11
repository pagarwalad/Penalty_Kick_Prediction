"""Clip selection, the match-level split, and batching.

Reconstructed from the report. Two things here matter more than they look:

* **The split is by match, not by clip.** Two fouls from the same game share
  teams, kit, camera setup and referee. Splitting at clip level leaks all of
  that into the test set and inflates the score.
* **"Other" outcomes are dropped.** Roughly 11.6% of fouls resume with
  something unrelated (advantage played, ball out for a corner). Those carry no
  signal about the referee's judgement of the foul itself.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .features import FeatureConfig, horizontal_flip
from .model import CLASSES

CLASS_INDEX = {name: i for i, name in enumerate(CLASSES)}

# SoccerNet v2 labels the event that *follows* the foul; these are the five we model.
LABEL_MAP = {
    "Indirect free-kick": "indirect_free_kick",
    "Direct free-kick": "direct_free_kick",
    "Yellow card": "yellow_card",
    "Red card": "red_card",
    "Yellow->red card": "red_card",     # second yellow is a sending-off
    "Penalty": "penalty",
}

CLIP_HALF_WINDOW_S = 0.5   # -0.5 s .. +0.5 s around the foul timestamp
FPS = 25


def parse_position_ms(event: dict) -> int | None:
    raw = event.get("position")
    return int(raw) if raw not in (None, "") else None


def extract_foul_events(labels_path: Path) -> list[dict]:
    """Pair each Foul with the next annotated event, keeping only the five outcomes."""
    data = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    annotations = data.get("annotations", [])

    events = []
    for ann in annotations:
        ms = parse_position_ms(ann)
        if ms is not None:
            events.append({"label": ann.get("label", ""), "ms": ms,
                           "half": ann.get("gameTime", "1 - 0:00").split(" - ")[0]})
    events.sort(key=lambda e: (e["half"], e["ms"]))

    out = []
    for i, ev in enumerate(events):
        if ev["label"] != "Foul":
            continue
        nxt = next((e for e in events[i + 1:] if e["half"] == ev["half"]), None)
        if nxt is None:
            continue
        outcome = LABEL_MAP.get(nxt["label"])
        if outcome is None:
            continue                      # the excluded "Other" bucket
        out.append({"match": Path(labels_path).parent.name,
                    "half": ev["half"], "ms": ev["ms"], "outcome": outcome})
    return out


def clip_bounds(ms: int) -> tuple[int, int]:
    """Frame indices for the 1-second window centred on the foul."""
    centre = round(ms / 1000 * FPS)
    half = round(CLIP_HALF_WINDOW_S * FPS)
    return max(centre - half, 0), centre + half


def match_level_split(items: list[dict], *, ratios=(0.8, 0.1, 0.1),
                      seed: int = 42) -> dict[str, list[dict]]:
    """Assign whole matches to train/val/test, greedily balancing rare classes.

    Matches are shuffled, then placed into whichever split is furthest below its
    target share of the rarest class that match contains — with 44 penalties in
    the whole corpus, a random match split routinely leaves a fold with none.
    """
    rng = random.Random(seed)
    by_match: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_match[it["match"]].append(it)

    matches = list(by_match)
    rng.shuffle(matches)

    rarity = {c: 0 for c in CLASSES}
    for it in items:
        rarity[it["outcome"]] += 1
    rank = {c: i for i, c in enumerate(sorted(rarity, key=lambda c: rarity[c]))}

    names = ["train", "val", "test"]
    splits: dict[str, list[dict]] = {n: [] for n in names}
    counts = {n: Counter() for n in names}

    def rarest(clips):
        return min((c["outcome"] for c in clips), key=lambda c: rank[c])

    matches.sort(key=lambda m: rank[rarest(by_match[m])])
    for m in matches:
        clips = by_match[m]
        key = rarest(clips)
        totals = {n: sum(counts[n].values()) or 1 for n in names}
        deficit = {
            n: ratios[i] - (counts[n][key] / max(sum(c[key] for c in counts.values()), 1))
            if sum(c[key] for c in counts.values()) else ratios[i]
            for i, n in enumerate(names)
        }
        # tie-break on overall size so train doesn't starve
        target = max(names, key=lambda n: (deficit[n], ratios[names.index(n)] - totals[n] / sum(totals.values())))
        splits[target].extend(clips)
        counts[target].update(c["outcome"] for c in clips)

    return splits


class FoulClips(Dataset):
    """Prebuilt clip features on disk: one .npz per clip with `seq` and `label`."""

    def __init__(self, files: list[Path], cfg: FeatureConfig | None = None,
                 augment: bool = False):
        self.files = list(files)
        self.cfg = cfg or FeatureConfig()
        self.augment = augment

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        rec = np.load(self.files[idx])
        seq = rec["seq"].astype(np.float32)
        label = int(rec["label"])
        if self.augment and random.random() < 0.5:
            seq = horizontal_flip(seq, self.cfg)
        return torch.from_numpy(seq), label

    def labels(self) -> list[int]:
        return [int(np.load(f)["label"]) for f in self.files]


def build_dataloaders(feature_dir: Path, *, batch_size: int = 32,
                      cfg: FeatureConfig | None = None):
    """Load prebuilt features laid out as <feature_dir>/{train,val,test}/*.npz."""
    cfg = cfg or FeatureConfig()
    feature_dir = Path(feature_dir)

    parts = {}
    for split in ("train", "val", "test"):
        files = sorted((feature_dir / split).glob("*.npz"))
        if not files:
            raise FileNotFoundError(f"no .npz clips under {feature_dir / split}")
        parts[split] = files

    train_ds = FoulClips(parts["train"], cfg, augment=True)
    val_ds = FoulClips(parts["val"], cfg)
    test_ds = FoulClips(parts["test"], cfg)

    counts = Counter(CLASSES[i] for i in train_ds.labels())

    # Oversample rare classes so a batch is not 68% indirect free-kicks.
    weights = [1.0 / max(counts[CLASSES[i]], 1) for i in train_ds.labels()]
    sampler = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=len(train_ds), replacement=True)

    meta = {"input_dim": cfg.frame_dim, "label_counts": counts}
    return (
        DataLoader(train_ds, batch_size=batch_size, sampler=sampler, drop_last=False),
        DataLoader(val_ds, batch_size=batch_size),
        DataLoader(test_ds, batch_size=batch_size),
        meta,
    )
