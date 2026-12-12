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

## S3. Segmentation rewrite (2026-12-12)
- `iris/segment.py`: compact-spot reflection mask + inpaint; pupil from the largest round dark blob (grey opening removes the LED ring, distance transform, then integro-differential refinement); iris by integro-differential search over the lateral sectors (each side scored separately, innermost strong peak, re-search when the band inside the circle is already sclera-bright); noise mask = annulus minus reflections, eyelids (per-column occlusion scan + robust parabola) and dark eyelash pixels. All sizes scale with the image; thresholds are percentiles.
- `python -m iris.segment` writes `results/segmentation/index.csv` and debug overlays to `results/debug/`.
- `tests/test_segment.py`: synthetic eye at 0.5x/1x/2x (circles within 2–3 px), mask excludes pupil/reflections/eyelid, featureless images fail, CASIA sample (skips without data).
- **Verified:** 2639/2639 CASIA images segment ok (100%; ≥ 95% required). Pupil r 25–68 px, iris r 85–122 px (median 106), ratio 0.25–0.59, usable mask fraction median 0.87 (min 0.41). 30 seeded random overlays checked by eye: pupil and iris circles on the boundaries in all 30. The 18 most occluded and the lowest-edge-contrast cases were also checked and looked right. `pytest -q` passes 16 of 16.

## S4. Normalization + iris code (2026-12-12)
- `iris/normalize.py`: Daugman rubber sheet (non-concentric pupil/iris circles) into a 64×512 strip via `cv2.remap`; the noise mask is unwrapped with nearest neighbour and samples outside the image are masked.
- `iris/encode.py`: 1-D log-Gabor along the angle (FFT, circular), wavelength 24 columns, sigma/f0 0.5; 2 phase bits per sample; code subsampled to 16×256×2; bits invalid where masked or the response is below 0.1× the row median (fragile bits). `Template` saves/loads `.npz`.
- `iris/pipeline.py`: `python -m iris.pipeline`, segment (raw) → CLAHE → normalize → encode, parallel, about 20 s for all of CASIA.
- `iris/match.py`: `pack_code` + `hamming_packed` (batched, uint64 per column, `np.bitwise_count`); `iris/evaluate.py`: `--features iriscode`, `--max-shift` (default 8).
- Removed the legacy scripts `preprocessing/`, `segmentation/`, `feature_extraction/`, `main.py` and the empty `recognition/`.
- **Verified:** 2639/2639 templates. `python -m iris.evaluate --features iriscode` (8932 genuine / 1M impostor pairs, seed 0): **EER 1.14%** (S2 baseline 15.6%), FRR@FAR=1% 1.19%, FRR@FAR=0.1% 1.69%, d′ 4.65, **rank-1 97.4%** (395 gallery, 2244 probes). Parameters were set once, up front, and not tuned on CASIA. `pytest -q` passes 23 of 23.
