# Iris Recognition System

Biometric identification from iris texture, using OpenCV and NumPy. The project has two parts:

1. **The algorithm.** It segments the iris, normalizes it (rubber sheet), encodes it as a binary iris code and matches by Hamming distance. Accuracy is validated on CASIA-Iris-Interval.
2. **A live local app.** It watches the webcam, detects a face, captures and crops the eyes, and identifies the person. If the person is unknown, it offers to register them.

Progress is tracked in `BACKLOG.md` (to do) and `BACKLOG_DONE.md` (done).

## Setup

Requires Python 3.11 or newer.

Windows:
```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:
```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Place the CASIA-Iris-Interval dataset at `data/CASIA-Iris-Interval/<subject>/<L|R>/*.jpg`. The dataset is not distributed with this repo. It is only needed to benchmark accuracy; the live app does not need it.

## Tests

```
.venv\Scripts\python -m pytest -q
```

## Segmentation

```
.venv\Scripts\python -m iris.segment [--debug 30] [--limit N]
```

Finds the pupil and iris circles and a noise mask (reflections, eyelids, eyelashes) for every CASIA image. Writes `results/segmentation/index.csv` (circles, ok flag, failure reason, usable-mask fraction), plus debug overlays to `results/debug/random/` (a seeded sample) and `results/debug/failed/`. From code: `iris.segment.segment(gray) -> Segmentation(pupil, iris, mask, ok, reason)`.

## Templates

```
.venv\Scripts\python -m iris.pipeline [--limit N] [--workers N] [--no-clahe]
```

For every CASIA image: segment (raw image) → CLAHE → Daugman rubber sheet (`iris/normalize.py`, a 64×512 polar strip, with the noise mask unwrapped the same way) → 1-D log-Gabor along the angle with the phase quantized to 2 bits (`iris/encode.py`). The code is subsampled to 16×256×2 bits, and bits that are masked or have a near-zero filter response are marked invalid. Writes `results/templates/<subject>/<eye>/<stem>.npz` (code, mask, strip, circles) and `results/templates/index.csv`. It runs in parallel, taking about 20 s for all 2639 images.

## Evaluation

```
.venv\Scripts\python -m iris.evaluate --features iriscode [--max-shift 8]
```

Iris codes are compared by masked fractional Hamming distance, taking the best of ±8 code columns (about ±11°) to absorb head tilt. The `legacy` feature set (the prototype's 8-dim vectors) can only be evaluated if its features are still in `results/features` (git tag `prototype`).

Writes `metrics.json` (EER, FRR at FAR 0.1% and 1%, d′, rank-1), a score histogram and a ROC curve to `results/eval/<run-name>/`. Genuine pairs share an identity (subject + eye); impostor pairs are sampled up to `--max-impostors`.

| Features | EER | FRR@FAR=1% | d′ | Rank-1 |
|---|---|---|---|---|
| legacy 8-dim Gabor (baseline) | 15.6% | 54.0% | 1.85 | 26.5% |
| iris code, log-Gabor, masked Hamming | **1.14%** | 1.19% | 4.65 | 97.4% |

## Enrollment and identification

`iris/database.py` keeps enrolled users in `db/` (gitignored): `users.json` (id, name, created), the iris templates per eye and an optional thumbnail. `Database.enroll(name, captures)` needs at least 3 good captures (≥ 25% valid bits) for each eye it is given, and at least one eye. `Database.identify({"L": t, "R": t})` compares each eye only with enrolled templates of the same eye, keeps each user's best distance per eye and averages the two eyes when both are available. It returns the best user, or unknown when the distance is above the threshold (default 0.40).

```
.venv\Scripts\python -m iris.database --simulate    # needs python -m iris.pipeline first
```

The simulation enrolls half of the CASIA subjects (first 3 images per eye; 112 users, 537 templates) and probes with their remaining images and with every image of the other half, who must come back unknown. Seed 0, threshold 0.40:

| Probe | Rank-1 | Correct identify | False reject | Misidentify | False accept (unenrolled) |
|---|---|---|---|---|---|
| one eye (823 known / 1239 unknown) | 99.8% | 99.3% | 0.7% | 0.0% | 0.0% |
| both eyes fused (326 / 428) | 100% | 100% | 0.0% | 0.0% | 0.0% |

With seeds 1 and 2 the one-eye false accept rate is 0.08% and 0.15%, so it is low but not exactly zero.

## Layout

- `iris/`: the package, containing shared config, Unicode-safe image I/O, the dataset index, segmentation (`segment.py`), rubber-sheet normalization (`normalize.py`), iris-code encoding (`encode.py`), the template pipeline (`pipeline.py`), template matching (`match.py`), the evaluation harness (`evaluate.py`) and the enrollment database with 1:N identification (`database.py`).
- The original prototype scripts were removed in S4. `git checkout prototype` shows them.
- `tests/`: the pytest suite.
