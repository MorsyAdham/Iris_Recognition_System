# Change log: what was wrong and how it was fixed

The original prototype is preserved at the git tag **`prototype`** (commit `19b0468`). The project had no version control before that commit, so it is the earliest snapshot. Its stage scripts (`preprocessing/`, `segmentation/`, `feature_extraction/`, `main.py`) are the original code, unchanged.

Every backlog step adds one entry here and is its own commit. The numbers in brackets refer to the defect list in `IMPROVEMENT_PLAN.md` §2.

To compare any file with the original:

```
git log --oneline prototype..HEAD          # one commit per step
git diff prototype HEAD -- <path>          # what changed in a file
git show prototype:<path>                  # the original file
```

Each entry uses the same fields:
- **Wrong:** the defect.
- **Fix:** what replaced it.
- **How:** the technique.
- **Where:** the files.
- **Why:** the reason for the approach.
- **Result:** the measured effect.

---

## S1. Repo foundation (commit `19b0468`)
- **Wrong:**
  - [10] The `venv/` pointed to another user's Python, and `requirements.txt` was empty.
  - [12] The Unicode-safe image I/O and the folder walk were copied into every script.
  - [13] The project had no git, README, tests or `.gitignore`.
- **Fix:**
  - A pinned `.venv` and `requirements.txt`.
  - A shared `iris/` package.
  - Git, a README, a pytest suite and a `.gitignore`.
- **How:**
  - `iris.io` reads with `np.fromfile` + `cv2.imdecode` and writes with `imencode().tofile`.
  - `iris.dataset.iter_samples()` returns samples in sorted order, with identity = subject + eye.
- **Where:** `iris/config.py`, `iris/io.py`, `iris/dataset.py`, `requirements.txt`, `.gitignore`, `README.md`, `tests/test_foundation.py`.
- **Why:**
  - `cv2.imread` fails on non-ASCII Windows paths.
  - A single, sorted dataset index makes every later stage reproducible, which also addresses [8].
- **Result:** the tests pass (Unicode-path round trip; 2639 images indexed).

## S1a. Portability (commit `c4b3bb2`)
- **Wrong:** the repo only ran on the original machine, and the tests required the dataset.
- **Fix:** cross-OS setup steps, `.gitattributes` line-ending rules, and dataset tests that skip when `data/` is missing.
- **Where:** `README.md`, `.gitattributes`, `BACKLOG.md`, `tests/test_foundation.py`.
- **Why:** the project has to run from a fresh clone on any laptop, and the CASIA license forbids redistributing the dataset.
- **Result:** fresh clone → new venv → `pytest -q` passes, with the dataset test skipped.

## S2. Matching and evaluation harness (commit `3e5840e`)
- **Wrong:** [1] `recognition/` was empty. Nothing compared two irises and nothing measured accuracy.
- **Fix:** template matching, plus an evaluation harness that reports standard biometric metrics.
- **How:**
  - Fractional Hamming distance counts only the bits valid in both masks. It is minimized over circular column shifts to allow for head tilt.
  - The legacy vectors use a z-scored Euclidean distance.
  - The harness compares genuine pairs (same subject + eye) with 1M seeded impostor pairs. It reports EER, FRR at FAR 0.1% and 1%, d′ and rank-1, and saves a histogram and a ROC curve.
- **Where:** `iris/match.py`, `iris/evaluate.py`, `tests/test_match_evaluate.py`.
- **Why:** a baseline number is needed first, so every later fix can be measured against it.
- **Result:** the baseline for the original 8-dim features:

  | EER | FRR@FAR=1% | FRR@FAR=0.1% | d′ | Rank-1 |
  |---|---|---|---|---|
  | 15.6% | 54.0% | 81.4% | 1.85 | 26.5% |

  This confirms defect [4]: the features carry little identity.
