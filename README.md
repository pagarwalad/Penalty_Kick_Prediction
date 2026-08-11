# Predicting Referee Decisions from Player Pose

Given one second of broadcast footage around a foul — reduced to nothing but player skeletons and the ball — can a model predict what the referee awarded? Free kick, yellow card, red card, or penalty?

Trained on **11,674 fouls** from SoccerNet v2, using 17 COCO keypoints per player fed to a 2-layer LSTM. Discarding pixels for pose makes the model view-invariant and cheap to train, at the cost of every cue that isn't body geometry.

> HKUST **COMP4471** — Deep Learning in Computer Vision · May 2025
> 📄 **[Read the full paper](docs/COMP4471-report.pdf)**

---

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/results-dark.png">
  <img alt="Left: confusion matrix over 1,032 held-out fouls, showing most predictions collapsing into the Direct Free Kick column. Right: per-class recall — Direct FK 55%, Indirect FK 30%, Yellow Card 20%, Penalty 25%, Red Card 12%." src="docs/results-light.png">
</picture>

| | |
|---|---|
| Accuracy | **31.5%** (5 classes; random = 20%) |
| Macro-F1 | **0.25** |
| Majority-class baseline | 68.5% accuracy, but macro-F1 ≈ 0.16 |

**The baseline row is the whole story.** Always guessing "indirect free kick" scores 68.5% accuracy and is a completely useless referee assistant. Optimising macro-F1 instead forces the model to attempt the rare classes it would otherwise ignore, and that trade is why headline accuracy sits *below* the naive baseline while being considerably more informative.

What the confusion matrix shows:

- **Direct free kick is the model's default answer.** It absorbs 450 of 707 indirect free kicks and 100 of 174 yellow cards. The model has learned "a foul happened" far better than it has learned severity.
- **Indirect vs. direct free kick** is the largest single error mass. Indirect kicks are often offside calls with no contact at all, so this pair *should* be separable — the fact that it isn't suggests the pose features aren't capturing the absence of a collision.
- **Red card and penalty are effectively unlearnable here** — 80 and 44 examples respectively across the entire corpus, against 7,064 indirect free kicks. A 160:1 imbalance.

There is also a ceiling that no architecture fixes: the label is *the referee's decision*, which depends on context outside the clip — accumulated warnings, prior fouls, game state. Two humans watching the same second of footage would not reliably agree either.

> The paper quotes ~41% accuracy in its abstract and results. The published confusion matrix sums to 325 correct of 1,032 = **31.5%**, and that matrix independently reproduces every per-class recall and the macro-F1 of 0.25 quoted in the text. The figures here are derived from the matrix.

## Method

```mermaid
flowchart TB
    SN["SoccerNet v2<br/>500 matches, 11,674 fouls"] --> PAIR["pair each foul with<br/>the next annotated event"]
    PAIR --> FILTER["drop 'Other' outcomes<br/>11.6% - advantage, corner"]
    FILTER --> CLIP["extract -0.5s to +0.5s<br/>25 frames at 25 fps"]
    CLIP --> POSE["pose estimation<br/>17 COCO keypoints per player"]
    POSE --> BALL["ball tracking<br/>keep the 2 nearest players"]
    BALL --> FEAT["normalise on the ball<br/>34P + 2 values per frame"]
    FEAT --> SPLIT["match-level split<br/>80 / 10 / 10"]
    SPLIT --> LSTM["2-layer LSTM, 128 hidden<br/>weighted cross-entropy"]
    LSTM --> OUT["5-way softmax"]
```

**Class distribution** — the central difficulty:

| Outcome | Count | Share |
|---|---:|---:|
| Indirect free kick | 7,064 | 60.5% |
| Yellow card | 1,740 | 14.9% |
| Direct free kick | 1,393 | 11.9% |
| Red card (incl. second yellow) | 80 | 0.7% |
| Penalty | 44 | 0.4% |
| *Other (excluded)* | *1,357* | *11.6%* |

Architecture, per the paper: two stacked unidirectional LSTMs at 128 hidden units, dropout 0.2, a 64-unit ReLU layer, then a 5-way softmax. Adam at 1e-3, batch size 32, weighted cross-entropy, early stopping around epoch 60. Bidirectional LSTMs, a TCN, and a transformer encoder were all tried; the transformer overfit at this dataset size and bidirectionality added parameters without accuracy, since the whole clip is available before prediction anyway.

---

## What's in this repository

**Please read this before judging the code.** The pipeline that produced the results above was never committed to version control — it lived on a team member's machine and is gone. What exists here:

| Path | What it is |
|---|---|
| `docs/COMP4471-report.pdf` | The paper. The primary artefact. |
| `docs/make_charts.py` | Regenerates the result figures from the published confusion matrix |
| `src/foul_prediction/` | **A reconstruction** of the pipeline, written from the paper's method section |
| `legacy/` | The original penalty-direction prototype the project started from, before it pivoted to foul outcomes |
| `data/` | SoccerNet `Labels-v2.json` for 16 Premier League matches |

The `src/` package is a faithful, runnable implementation of what the paper describes — not the code that produced the numbers. It has not been trained end-to-end, because doing so requires the SoccerNet v2 video corpus, which is gated behind a signed NDA.

```
src/foul_prediction/
├── features.py   # pose -> ball-centred feature vectors, flip augmentation
├── dataset.py    # foul/outcome pairing, match-level split, oversampling
├── model.py      # the LSTM, inverse-frequency class weights
└── train.py      # weighted CE, macro-F1 early stopping, confusion matrix
```

Two decisions in there are worth more than the model itself:

**Splitting by match, not by clip.** Two fouls from the same game share teams, kit, stadium, camera setup and referee. A clip-level split leaks all of that into the test set and quietly inflates the score. `dataset.py` assigns whole matches, and biases the assignment so each fold actually receives some of the rare classes — with 44 penalties in the entire corpus, a naive random match split routinely leaves a fold with zero.

**Ball-relative coordinates.** Keypoints are re-centred on the ball and scaled by frame size, so the model sees the geometry of the challenge rather than where in the broadcast frame it happened. Missing keypoints stay at exact zero so "not detected" stays distinguishable from "detected at the origin".

### Running it

```bash
pip install -r requirements.txt
python -m foul_prediction.train --features path/to/features --epochs 100
```

Expects prebuilt clip features as `<features>/{train,val,test}/*.npz`, each holding a `seq` array of shape `(25, 70)` and an integer `label`. Building those needs the SoccerNet videos and a pose estimator; `features.py` provides the per-frame construction, and `dataset.py:extract_foul_events` does the foul/outcome pairing from the `Labels-v2.json` files already in `data/`.

## Limitations

- **Not the original code.** Reconstructed from a written method section; details the paper didn't specify are my choices, not the team's.
- **Never trained end-to-end.** No claim is made that this reproduces 31.5% — reproducing it needs NDA-gated video.
- **Rare classes are beyond rescue at this scale.** 44 penalties will not support learning a penalty detector, whatever the loss weighting.
- **2D pose discards depth.** Whether a tackle was studs-up or how much force was involved is largely invisible in 2D keypoints, and that is exactly what separates a yellow from a red.
- **The labels encode human bias.** The model is trained to predict what referees *did*, including their inconsistencies — not what the laws of the game say should have happened.

## Credits

HKUST COMP4471 · **Shahman Ali**, **Pranav Agarwal**, **Ka Ho Eric Zhang** · May 2025

Dataset: [SoccerNet v2](https://www.soccer-net.org/) (Giancola et al.). Access requires agreeing to their terms; no video is redistributed here.
