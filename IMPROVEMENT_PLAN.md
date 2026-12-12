# Iris Recognition System: Review & Improvement Plan

_Reviewed 2026-12-12_

## 1. What the project is

This is a classical iris-recognition pipeline in Python (OpenCV and NumPy) built on **CASIA-Iris-Interval**. The dataset has 2639 grayscale images of 320×280 pixels, from 249 subjects, with left and right eyes stored separately. The code has three stage scripts (about 290 lines in total) that run one after another:

| Stage | Script | What it does now |
|---|---|---|
| 1. Enhancement | `preprocessing/enhancement.py` | Applies CLAHE contrast enhancement and writes `results/preprocessed/` |
| 2. Segmentation | `segmentation/iris_segmentation.py` | Blurs the image, runs `HoughCircles`, keeps the largest circle, **draws** it on the image and writes `results/segmentation/` |
| 3. Features | `feature_extraction/feature_extraction.py` | Applies 4 Gabor filters to the whole image and stores the mean and std of each, giving an **8-number** vector in `results/features/*.npy` |
| (4. Recognition) | `recognition/` | **Empty folder** |
| Demo | `main.py` | Counts the images and shows the first one |

The aim is the standard Daugman-style pipeline (segment → normalize → encode → match), but only the first stage is implemented correctly.

## 2. What is wrong (ranked by severity)

### Critical: the system does not recognize anyone yet
1. **There is no matching or evaluation stage.** `recognition/` is empty. Nothing compares two irises or decides "same person / different person", and nothing measures accuracy (FAR/FRR, EER, ROC, rank-1). Without this stage there is no way to tell whether any change helps.
2. **Feature extraction reads the segmentation *visualizations*.** `feature_extraction.py` loads `results/segmentation/*.jpg`, the images with green and red circles drawn on them. Those drawn pixels go straight into the Gabor responses. The segmentation result (center and radius) is never saved as data.
3. **Segmentation finds the pupil, not the iris.** With `minRadius=15, maxRadius=70` on 320×280 images, the median detected radius is about 45 px, which matches the pupil boundary. I confirmed this visually on sample outputs. The iris/sclera boundary (about 80–120 px) is never searched for, so the iris region is never actually defined.
4. **The features carry no identity.** Eight global statistics (mean and std of 4 Gabor responses) are computed over the *whole eye image*, including eyelids, eyelashes, skin and the drawn circles. They describe overall brightness and texture, not iris patterns. The image is never normalized (no rubber-sheet unwrapping), no noise mask is applied, and no binary iris code is produced.

### Major: correctness and data quality
5. **Failures are counted as successes.** When `HoughCircles` finds nothing, the image is still saved and counted as "processed". There is no record of which images failed to segment.
6. **The pipeline makes no attempt to handle occlusion.** There is no eyelid or eyelash detection and no mask for the specular reflections, which are clearly visible in CASIA-Interval pupils.
7. **Each stage re-encodes the image as JPEG**, so compression artifacts build up before texture analysis.
8. **The feature order is not deterministic.** `feature_extraction.py` uses unsorted `rglob`, unlike the other stages.
9. **The parameters are hard-coded.** Hough parameters, the Gabor kernel and the resize target (`320×280`, which is already the native size, so that resize does nothing) are fixed in the code, have not been tuned or validated, and are not in any config.

### Engineering and housekeeping
10. **The environment is broken.** The 591 MB `venv/` points to another machine's Python and does not run. `requirements.txt` is empty.
11. **Scripts do their work at import time.** Only one stage has a `main()` and a `__main__` guard. There is no single entry point and no CLI, and `main.py` does not run the pipeline.
12. **Code is duplicated.** The Unicode-safe image read/write code and the "walk the folder and mirror the tree" logic are copied into every script.
13. **There is no version control, README, tests or `.gitignore`.** `Thumbs.db` files are mixed into `data/`, and 170 MB of generated `results/` sits next to the source code.

## 3. Improvement plan

### Phase 0: Foundation (½ day)
- [ ] `git init`, then add a `.gitignore` covering `venv/`, `results/`, `data/`, `__pycache__/` and `Thumbs.db`.
- [ ] Delete the broken venv, recreate it, and pin `opencv-python`, `numpy`, `matplotlib`, `scipy` and `pytest` in `requirements.txt`.
- [ ] Move shared code into one package, for example `iris/`:
  - `io.py`: `read_gray(path)` and `write_image(path, img)`, using the Unicode-safe `np.fromfile`/`imdecode` pattern.
  - `dataset.py`: iterates over `(path, subject, eye, index)` in sorted order. The **identity label is `subject + eye`**.
  - `config.py` or `config.yaml`: all parameters in one place.
- [ ] Give every stage pure functions plus a `main()` guard. Add a CLI such as `python -m iris run --stage all|segment|encode|evaluate`.
- [ ] Write lossless intermediates (PNG or `.npy`), or keep everything in memory and only cache the final templates.
- [ ] Add a short README explaining how to get the dataset, set up the environment and run the pipeline.

### Phase 1: Real segmentation (1–2 days)
- [ ] Detect the **pupil** first. A dark-region threshold or Hough with the 20–70 px range works well on CASIA-Interval. Fill the specular reflections before detection, for example with a threshold on bright spots followed by `cv2.inpaint`.
- [ ] Detect the **iris** boundary second, searching radii of about 1.5–4× the pupil radius near the pupil center. Use Daugman's integro-differential operator, or Hough on a vertical-edge map.
- [ ] Build a **noise mask** covering the eyelids (fit parabolas or lines, or exclude the upper and lower arcs as a baseline), the eyelashes (dark-pixel threshold) and the reflections.
- [ ] Save `pupil(x, y, r)`, `iris(x, y, r)`, a success flag and the mask as **data** (`.npz` or a CSV/JSON index). Keep overlay drawings only as an optional debug output in a separate folder.
- [ ] Track the segmentation success rate. Check about 50 random overlays by eye.

### Phase 2: Normalization and encoding (1–2 days)
- [ ] Implement **Daugman rubber-sheet normalization**, which unwraps the iris ring into a fixed polar strip of about 64×512 (radial × angular). Unwrap the noise mask the same way.
- [ ] Encode with **1-D log-Gabor** (Masek-style) or 2-D Gabor filtering along the angular direction, then quantize the phase into 2 bits per sample. The result is a binary **iris code** plus a **mask code**.
- [ ] Replace the 8-number vector completely. Optionally keep it as a weak baseline to compare against.

### Phase 3: Matching and evaluation (1 day). Build this first if you want feedback early.
- [ ] **Matching** uses the fractional Hamming distance over bits that are valid in both masks, minimized over circular shifts of about ±8–16 columns to allow for head tilt.
- [ ] **Evaluation protocol:**
  - Compute all genuine pairs (same subject and eye) and a sample or all of the impostor pairs.
  - Plot the genuine and impostor HD histograms.
  - Report the ROC/DET curve, the **EER**, FRR at fixed FAR, and the decidability index d′.
  - Report rank-1 identification accuracy using a gallery/probe split.
- [ ] Save the metrics and plots to `results/eval/` so that every change can be compared against earlier runs.

### Phase 4: Quality and tests (ongoing)
- [ ] Write unit tests:
  - the I/O round trip;
  - normalization on a synthetic ring image;
  - Hamming distance (identical codes give 0, random codes give about 0.5, a shifted code still matches);
  - segmentation on 3–5 fixture images with known circles.
- [ ] Write a regression test that fails if EER on a fixed small subset gets worse.
- [ ] Optionally add `ruff` for linting and formatting.

### Phase 5: Stretch goals
- [ ] Tune the parameters on a validation split and keep a separate test split.
- [ ] Add a learned approach for comparison, such as a U-Net for segmentation or a CNN embedding on the normalized strips, and compare it with the classical pipeline on the same protocol.
- [ ] Build a small enroll/verify demo: enroll an image, then verify a probe against the stored templates.

## 4. Suggested order
Phase 0 → **Phase 3 skeleton (matching + EER on the current features, to get a baseline number)** → Phase 1 → Phase 2 → rerun Phase 3. The baseline gives you a real number to beat. Correct Daugman/Masek pipelines on CASIA-Interval usually reach an EER of a few percent, and the current 8-number features are expected to do far worse. That is not measured yet.

## 5. Target structure
```
iris/
  __init__.py  __main__.py   # CLI
  config.py    io.py    dataset.py
  enhance.py   segment.py   normalize.py   encode.py   match.py   evaluate.py
tests/
results/  (gitignored)  segmentation/ templates/ eval/ debug/
```
