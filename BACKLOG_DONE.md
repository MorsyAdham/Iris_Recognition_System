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

## S5. Enrollment database + 1:N identification (2026-12-12)
- `iris/database.py`: `Database(root)` store in `db/` (`users.json` UTF-8 + `users/<id>/<L|R>_<n>.npz` + `thumb.png`, paths from the user id, never the name); gallery packed once per eye. `enroll(name, captures)` needs ≥ 3 good captures (≥ 25% valid bits) for every supplied eye, at least one eye. `identify(probe)` → `Identification(user | None, distance, per-eye distances, candidate)`: same-eye matching only, best template per user, mean of the two eyes when both are present, unknown above the threshold (default 0.40). `delete`, `get`, `thumbnail`.
- `python -m iris.database --simulate`: half of the subjects enrolled (seeded), first 3 images per eye enrolled, the rest are probes; the other half are unknown probes; single-eye and fused (i-th L + i-th R) probes; writes `results/eval/identify_sim.json`.
- `tests/test_database.py`: 10 tests (identify, single eye, stranger unknown, fusion with a weak eye, no L/R crossing, enrollment rules, persistence + delete, Unicode name + thumbnail, CASIA simulation that skips without templates).
- **Verified:** seed 0, 112 users / 537 gallery templates (19 eyes with < 4 images excluded), threshold 0.40: one eye (823 known / 1239 unknown probes) rank-1 99.76%, correct identify 99.27%, false reject 0.73%, misidentify 0%, **false accept 0.00%**; fused (326 / 428) rank-1 100%, correct identify 100%, **false accept 0.00%**. Seeds 1 and 2: one-eye correct identify 99.4% / 98.5%, false accept 0.08% / 0.15%; fused false accept 0% / 0.20%. Threshold 0.40 set before the first run and checked on the enrolled half only (0.1%/1% open-set FAR points at 0.413/0.422, so 0.40 is just below the 0.1% point), not tuned on the unknown half. Observed afterwards: the false accept rate is 35% at 0.44. `pytest -q` passes 33 of 33.

## S6. Live camera pipeline (2026-12-12)
- Dependencies: `mediapipe==1.4.0` (wheels for Windows, Linux and macOS, Python 3.11–3.14); `opencv-python` replaced by `opencv-contrib-python` (mediapipe needs it, and it is a superset). The Face Landmarker model is downloaded into `models/` (gitignored) on first run.
- `iris/camera.py`: capture thread (highest resolution; camera from `--camera`, `IRIS_CAMERA`, config, else auto-detect, which skips blank virtual cameras); MediaPipe Face Landmarker on a 640 px copy; per-eye crop of 2.6× the landmark iris radius from the full frame, resized to 280 px; red-channel grey; quality gate (iris ≥ 12 px, native-resolution Laplacian variance ≥ 60, openness ≥ 0.20, motion ≤ 0.12 of the radius); seeded segmentation, noise mask clipped to the eyelid contour; `Voter` (K = 3 consistent good frames → user or unknown); `--debug` live window, `--seconds N --save` headless.
- `iris/segment.py`: `segment(gray, seed=None)`. Seeded mode searches the iris within ±15% of the seed, then the pupil inside it, else assumes a concentric pupil (and then uses the darkest 1% as the pupil grey level for the lash threshold). Unseeded (CASIA) behaviour is unchanged. `make_template(..., seed, region)`.
- `tests/test_camera.py`: 9 tests (eye labels and geometry, crop placement, grey modes, blank-frame rejection, camera index precedence, quality gate, eyelid region, voter, seeded segmentation with an invisible pupil); none needs a camera or the model.
- **Verified:** with the user at 25–40 cm from camera 0 (1920×1080), `python -m iris.camera --debug --seconds 30 --save`: 9.8 fps, **2.4 good frames/s** (≥ 1 required), 92 good eye captures, iris radius 21–28 px (p10–p90). This ran while a full CASIA rebuild used every core; an earlier run without that load gave 5.7 good frames/s. 12 random saved overlays checked by eye: the iris circle is on the iris/sclera edge and the mask stays inside the eyelids in 11 of 12 (one has a wrong pupil and lower lid). Red vs luminance on 232 ungated crops: 43% vs 17% segment and encode. CASIA unchanged: 2639/2639 templates, EER 1.14%, rank-1 97.4%. `pytest -q` passes 42 of 42.

## S10. Project explainer and presentation page (2026-12-13)
- `iris/web/explain/`: a static "How it works" page, served by the app at `/explain/` (new rail item) and working when opened straight from the file, offline (local fonts, data as a script, relative paths).
- Flow: the idea and why the iris; the pipeline as a bar of measured stage times plus nine steps, each with a real picture; six algorithms (seeded integro-differential circle search vs the prototype's Hough, rubber sheet, log-Gabor 2-bit phase code, masked shifted Hamming distance, K-frame vote, eye-region LBP/HOG), each with what, why and a picture or chart; results (EER, rank-1, open-set table, distance histogram with a threshold slider, ROC, prototype vs now, iris size CASIA vs webcam, webcam distances per matcher); the app's six screens with labelled parts; the tools with an architecture diagram; limits and next steps.
- `python -m iris.explain` builds `data.js` and the pictures from `results/eval/*` and the webcam sessions (numbers only). `iris.evaluate` now also writes `curves.json`. `iris.app --demo FILE --db DIR --rec DIR` plays a photo or clip instead of the camera.
- Published on GitHub Pages (https://morsyadham.github.io/Iris_Recognition_System/) by `.github/workflows/pages.yml`, and linked at the top of the README. The "Open the app" link shows only when the local app serves the page.
- No team faces and no CASIA images: the pictures come from a CC BY 2.0 stock portrait and a CC0 close-up eye, credited on the page.
- **Verified:** design inspector (`inspect.mjs`) at 1440, 768 and 390: 0 FAIL, 1 WARN (no video: no openly licensed eye clip fits; the moving picture is the slowly turning hero iris). The lower half of the page, past the inspector's 12 screens, was inspected separately: no FAIL apart from the missing title that cutting off the top causes. Every chart is drawn from `data.js`, which the build fills from the result files (the vote chart from a recorded session's `analysis.json`); `tests/test_explain.py` checks that every referenced file exists and that the build works with no results folder. Opened from `file://` in headless Chrome: numbers and charts render. `pytest -q` passes 69 of 69. The "reader with no programming background" check is by design (a plain-language line under every technical term) and still needs a human reader.

## S12. How it works page as a scroll story (2026-12-14)
- `iris/web/explain/`, the How it works page (also on GitHub Pages), was rebuilt after the user's own study-guide site:
  - a split hero and a contents list;
  - five pinned scenes (the idea, one photo through every step, why these methods, how well it works with "nobody", the webcam problem), where the picture and words change beat by beat on scroll;
  - a spotlight window and a bobbing label that point where to look;
  - then the threshold to drag, the app screens and the glossary.
- Data-driven from `data.js`, local fonts, credited stock pictures only, works from the file and offline, plain-list fallback without script or with reduced motion.
- **Verified:**
  - The user approved the look.
  - Design inspector: 0 FAIL at 1440/768/390.
  - Scene checker: all five scenes run on desktop, phone and reduced motion.
  - The page opens from the file, from `/explain/` and from GitHub Pages (deploy succeeded).
  - `pytest -q`: 77 passed.

## S7a. Webcam matchers + analysis page (2026-12-14)
- Three pluggable matchers (iris code, eye region LBP+HOG, face SFace), raw shots kept at registration, and an Analysis page that records, analyses and enrolls from a session (built 2026-12-12/13, see CHANGES.md).
- Calibrated on 7 recorded sessions, the user in 6 and a second person in 1 (`python -m iris.session --evaluate`, report in `results/eval/webcam.json`). The face matcher is the default decider at 0.68, and the eye threshold is its EER point, 0.13.
- **Verified:**
  - Cross-session, per matcher:
    - iris: EER 52.6%, d′ 0.14.
    - eye region: EER 35.0%, d′ 0.83. The old 0.25 let in 99.1% of impostor scores.
    - face: EER 2.4%, d′ 4.68. At 0.68 it gives FAR 1.6% (16 of 1,021) and FRR 2.8% (75 of 2,705). The held-out folds give FAR 3.3% and 1.2%, FRR 1.4% and 4.0%.
  - Live check through the app (`Engine` with a recorded session played as the camera, `--demo`), on a temporary database holding only the user, enrolled from one session:
    - two other sessions of the user: identified in every result (93 of 93, 96 of 96);
    - the second person's session: Not registered in every result (96 of 96).
  - `pytest -q` passes 78 of 78.
  - Caveats:
    - The impostor side is one person in one session.
    - The live check replays recorded webcam frames; it was not a person sitting at the camera.

## S11. Upload mode, shot counts and several people at once (2026-12-15)
- A Live / Upload switch: photos and videos are identified, or registered as a user, through the camera's own steps. Settings hold the iris shots per eye (3–20) and the face shots (3–40), used by live, upload and session registration. Up to 4 faces are tracked, voted on and labelled at once, live and in uploads, and every matcher's answer is shown per face (see CHANGES.md).
- **Verified** on recorded sessions of two real people, on a scratch database (face matcher at 0.68; Settings set to 7 iris shots per eye and 12 face shots):
  - The user was registered from 10 photos (R 4 iris shots, 10 face shots, capped by what passed the gate). The second person was registered from a video (L 7, R 7, 12 face shots).
  - Each was identified from a different photo and a different video. For the second person these were later frames of their only session.
  - A group photo and a group video identified both people at once.
  - Played as the live camera: Second in 96 of 96 results and User in 93 of 93. A short session of the user that scores poorly throughout gave User in 52 of 62. The group clip identified both tracks at once (96 of 96 each).
  - The second person was Not registered in a photo (0.872) and a video (0.883) before their registration.
  - `pytest -q` passes 78 of 78. The upload tests run without a camera.
  - Caveat: the live legs replay recorded frames, as in S7a, not people at the camera.

## S7. Local UI (2026-12-15)
- `python -m iris.app` (or `run.bat` / `run.sh`) serves the app at `http://127.0.0.1:8000`. It has these screens:
  - Live: video with a face/eye overlay and a distance guide, the snapshot, the eye crops, the segmentation, the strip and the result card.
  - Register: the prompt with a 30 s cooldown, then guided multi-shot capture with per-eye progress, a name and save.
  - Users: list, view, delete.
  - Settings: camera, threshold, shot counts.
  - Analysis and Upload, from S7a and S11.
- **Verified** through the app's own endpoints (the calls `app.js` makes), on a scratch database, with recorded webcam sessions played as the camera (`--demo`), face matcher at 0.68:
  - Empty database, user session 1: Not registered, and "Register this person?" offered. `register/start` captured L 5 and R 5 iris shots and 10 face shots (minimum 3 per eye), then `register/save` stored "User". The same clip then gave User at a distance of 0.019–0.033.
  - User session 2, played live: User in 132 of 132 results, and the prompt never shown.
  - The second person's session: Not registered in 143 of 143 results, with the prompt offered. After Dismiss, the prompt stayed hidden (cooldown).
  - `pytest -q`: 78 passed.
  - Caveats: the camera frames were replayed from recordings, not a person at the camera. The Chrome extension was not connected, so the page's buttons were driven through their endpoints and not clicked.
