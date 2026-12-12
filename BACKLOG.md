# Backlog

Work only the **top** item. When its acceptance check passes:
1. Move it to `BACKLOG_DONE.md` with the date and the verification result.
2. Commit locally.
3. Report, then wait for "start next in line".

Run every command from the repo root with `.venv\Scripts\python`.

**Portability rule (applies to every step).** The repo must work after a fresh `git clone` on someone else's laptop (Windows, macOS or Linux):
- Use relative paths via `iris.config` only. No machine-specific paths, no hard-coded camera index (make it configurable, with auto-detect as the default).
- Pin every dependency in `requirements.txt`, and only use packages that have wheels for the supported Python versions (3.11–3.14).
- Downloaded models (for example face detectors) are either fetched automatically on first run into a gitignored cache, or committed if their license allows and they are small.
- **The app must run without the CASIA dataset.** `data/` is only needed for `iris.evaluate` and the pipeline benchmarks. Tests that need it skip cleanly.

**Webcam limit.** CASIA images are near-infrared close-ups with an iris radius of about 100 px. A laptop RGB webcam (cam 0 is 1920×1080, cam 1 is 1280×720) gives a visible-light iris of roughly 15–40 px when the person sits close, and dark irises show little texture. CASIA EER proves the algorithm. The live app depends on getting the person close, a quality gate, several enrollment shots and a vote across several frames, with its threshold calibrated on webcam data.

---

## S2. Matching + evaluation harness (baseline)
**Goal:** get an accuracy number before changing anything, so every later step can be measured against it.
- `iris/match.py`: fractional Hamming distance with masks, minimized over circular column shifts (±N). Also a plain distance for the legacy float vectors.
- `iris/evaluate.py`:
  - genuine pairs = same `identity` (subject + eye); impostor pairs = all other pairs, sampled if there are too many;
  - outputs EER, FRR@FAR=0.1%/1%, d′ and rank-1 accuracy (first image of each identity as gallery, the rest as probes);
  - saves the histogram and ROC to `results/eval/<run-name>/`, plus `metrics.json`.
- Baseline run on the existing legacy 8-dimensional features (`results/features`).
- Tests: HD(a, a) = 0; HD(random, random) ≈ 0.5; a shifted code matches with a shift.

**Accept:** `python -m iris.evaluate --features legacy` writes `metrics.json` with a baseline EER, and `pytest -q` passes.

## S3. Segmentation rewrite (the core identification fix, part 1)
**Goal:** find the real pupil and iris boundaries and mask out noise. Store the results as data, not as drawings.
- `iris/segment.py`:
  - fill the specular reflections (bright threshold + `cv2.inpaint`);
  - find the pupil (dark threshold / Hough, r ≈ 20–70 px on CASIA);
  - find the iris boundary (integro-differential operator or Hough on vertical edges, r ≈ 1.5–4× pupil, center near the pupil);
  - build a noise mask for eyelids, eyelashes and reflections.
- Returns `Segmentation(pupil=(x, y, r), iris=(x, y, r), mask, ok, reason)`. Parameters scale with image size, so the same code works on webcam eye crops later.
- Runs over CASIA, saves `results/segmentation/index.csv` with circles and the ok flag, and writes optional debug overlays to `results/debug/`.

**Accept:** segmentation succeeds on ≥ 95% of CASIA images; 30 random debug overlays reviewed by eye with the iris circle on the iris/sclera boundary; tests pass.

## S4. Normalization + iris code (the core identification fix, part 2)
**Goal:** a real iris template.
- `iris/normalize.py`: Daugman rubber sheet producing a 64×512 polar strip, with the mask unwrapped the same way.
- `iris/encode.py`: 1-D log-Gabor along the angular direction, phase quantized to 2 bits per sample, giving a code and a mask code. Templates are saved as `.npz`.
- `python -m iris.pipeline` runs CLAHE → segment → normalize → encode over CASIA.
- Rerun S2's evaluation on the iris codes.
- Remove the legacy stage scripts (`preprocessing/`, `segmentation/`, `feature_extraction/`, `main.py`) once they are replaced.

**Accept:** CASIA EER is a few percent at most (target < 5%) and clearly better than the S2 baseline; rank-1 accuracy is reported; tests pass.

## S5. Enrollment database + 1:N identification
**Goal:** the back end for register and identify.
- `iris/database.py`: a local store in `db/` (gitignored) holding users (id, name, created), several templates per eye and a thumbnail.
- `identify(templates) -> (user | None, distance, per-eye detail)`. Best match over all enrolled templates; fuse the left and right eyes when both are available; return "unknown" when the distance is above the threshold.
- `enroll(name, captures)` requires ≥ 3 good captures per eye.
- Unit tests with synthetic templates; a CASIA simulation that enrolls half the identities and checks that the other half come back "unknown".

**Accept:** the CASIA simulation gives good rank-1 accuracy for enrolled identities and a low false-accept rate for unenrolled ones (numbers recorded); tests pass.

## S6. Live camera pipeline
**Goal:** go from a webcam frame to a quality-checked eye crop and then to a template.
- Add dependencies: `mediapipe` (Face Mesh with iris landmarks gives the eye corners and the iris center and radius). The fallback is OpenCV YuNet or Haar cascades.
- `iris/camera.py`: capture thread (highest resolution, camera index from config) and face detection. When a face is found:
  - take a snapshot;
  - crop each eye with padding;
  - convert to grayscale using the red channel or a luminance mix (decided experimentally);
  - run the quality gate: minimum iris radius in pixels, sharpness (Laplacian variance), eye openness (eyelid landmarks), no motion blur;
  - seed segmentation with the MediaPipe iris circle.
- Voting: decide "identified" or "unknown" only after K consistent good frames.
- Script `python -m iris.camera --debug` shows the crops and quality scores live.

**Accept:** at about 25–40 cm from the camera, ≥ 1 good eye capture per second on the user's machine; segmentation overlay on the crop looks right.

## S7. Local UI (the second priority)
**Goal:** a polished local app that runs from one command.
- Stack: FastAPI + uvicorn server (camera and pipeline in Python), browser front end served at `http://127.0.0.1:8000`, MJPEG or WebSocket video stream.
- Load the `design-taste-frontend` skill in app-screen mode before building.
- Main screen:
  - live video with a face/eye overlay and a distance guide ("move closer");
  - side panel showing the latest snapshot, left/right eye crops, the segmentation overlay, the unwrapped strip, then the result card (name + confidence, or **Not registered**).
- Unknown flow:
  - a prompt asks "Register this person?" with a cooldown so it does not repeat;
  - a guided multi-shot capture (≥ 3 per eye with progress);
  - name entry and save.
- Users page: list, view, delete. Settings: camera index, threshold.
- `python -m iris.app` starts it.

**Accept:** a person can register through the UI end to end and is then identified live; an unregistered person is reported as such and offered registration.

## S8. Webcam threshold calibration + tests + polish
- Collect webcam templates (the user plus volunteers), plot genuine and impostor distances, set the threshold, and record the results in the README.
- Clean up the README (how it works, results tables, screenshots); expand tests; add `ruff` lint.

- One-step setup scripts: `setup.bat` (Windows) and `setup.sh` (macOS/Linux) create `.venv` and install the requirements. Matching `run.bat`/`run.sh` start the app.

**Accept:**
- a documented webcam false-accept/false-reject rate at the chosen threshold;
- `pytest -q` and `ruff check .` pass;
- **fresh-clone test:** clone the repo into a temp folder with no `data/`, `db/` or `.venv`, run the setup script, and check that tests pass (dataset tests skipped) and the app starts and opens the camera.
