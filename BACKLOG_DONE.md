# Backlog: Done

Completed steps, newest last. Each entry records the date and how it was verified.

## S1. Repo foundation (2026-12-12)
- `git init`, `.gitignore` (excludes the venvs, `data/`, `results/`, `db/` and `captures/`)
- `.venv` on Python 3.14 with pinned `requirements.txt`
- `iris/` package: `config.py`, `io.py` (Unicode-safe read/write), `dataset.py` (sorted samples, identity = subject + eye)
- `README.md`, `tests/test_foundation.py`
- **Verified:** `pytest -q` passes 2 of 2 (Unicode-path I/O round trip; dataset index = 2639 images, L+R, sorted)
