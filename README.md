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

## Evaluation

```
.venv\Scripts\python -m iris.evaluate --features legacy
```

Writes `metrics.json` (EER, FRR at FAR 0.1% and 1%, d′, rank-1), a score histogram and a ROC curve to `results/eval/<run-name>/`. Genuine pairs share an identity (subject + eye); impostor pairs are sampled up to `--max-impostors`.

| Features | EER | FRR@FAR=1% | d′ | Rank-1 |
|---|---|---|---|---|
| legacy 8-dim Gabor (baseline) | 15.6% | 54.0% | 1.85 | 26.5% |

## Layout

- `iris/`: the package, containing shared config, Unicode-safe image I/O, the dataset index, template matching (`match.py`) and the evaluation harness (`evaluate.py`).
- `preprocessing/`, `segmentation/`, `feature_extraction/`: the original prototype stage scripts. These are being replaced by `iris/` modules (see the backlog).
- `tests/`: the pytest suite.
