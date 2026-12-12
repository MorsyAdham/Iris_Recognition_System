# Backlog: Done

Completed steps, newest last. Each entry records the date and how it was verified.

## S1. Repo foundation (2026-12-12)
- `git init`, `.gitignore` (excludes the venvs, `data/`, `results/`, `db/` and `captures/`)
- `.venv` on Python 3.14 with pinned `requirements.txt`
- `iris/` package: `config.py`, `io.py` (Unicode-safe read/write), `dataset.py` (sorted samples, identity = subject + eye)
- `README.md`, `tests/test_foundation.py`
- **Verified:** `pytest -q` passes 2 of 2 (Unicode-path I/O round trip; dataset index = 2639 images, L+R, sorted)

## S1a. Portability groundwork (2026-12-12)
- Removed the broken `venv/` from the other machine. Added `.gitattributes`, cross-OS setup steps in the README, and a portability rule in `BACKLOG.md` that every step must follow. The dataset test now skips when `data/` is missing.
- **Verified:** fresh clone to a temp folder → new venv → `pip install -r requirements.txt` → `pytest -q` passes (dataset test skipped).

## S2. Matching + evaluation harness (2026-12-12)
- `iris/match.py`: masked fractional Hamming distance minimized over circular column shifts (returns the best shift); Euclidean distance for float vectors.
- `iris/evaluate.py`: genuine pairs = same identity, impostors sampled (default 1M, seeded); EER, FRR@FAR=0.1%/1%, d′, rank-1 (first image per identity as gallery); writes `metrics.json`, `histogram.png`, `roc.png` to `results/eval/<run-name>/`.
- `tests/test_match_evaluate.py`: HD(a, a) = 0, HD(random) ≈ 0.5, shifted code matches at the right shift, masked bits ignored, pair counts, metrics on separable vs random data.
- **Verified:** `python -m iris.evaluate --features legacy` → 2639 templates, 395 identities, 8932 genuine / 1M impostor pairs: **EER 15.6%**, FRR@FAR=0.1% 81.4%, FRR@FAR=1% 54.0%, d′ 1.85, rank-1 26.5%. `pytest -q` passes 9 of 9.
