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

## S3. Segmentation rewrite
- **Wrong:**
  - [3] Hough with a 15–70 px radius found the pupil, never the iris/sclera boundary.
  - [2] The circles were only drawn into JPEGs, which the next stage then read as image data.
  - [5] Failed images were counted as processed.
  - [6] There was no handling of reflections, eyelids or eyelashes.
  - [7] Every stage re-encoded the image as JPEG.
  - [9] Hard-coded, untuned parameters.
- **Fix:** a real segmenter that returns circles and a noise mask as data, with an ok flag and a failure reason.
- **How:**
  - Reflections: small, compact, very bright spots (white top-hat), dilated and inpainted.
  - Pupil: a grey opening erases the LED ring, then the largest round dark blob (distance transform) gives the coarse circle, refined by an integro-differential search.
  - Iris: integro-differential search near the pupil over the left and right lower sectors only (the upper arc is under the eyelid). Each side is scored separately so a shadow on one side cannot cancel the edge on the other; the innermost strong peak wins, and the search is repeated inside if the band just inside the circle is already sclera-bright.
  - Mask: iris annulus minus reflections, eyelids (scan each column from the pupil outwards to the first run of lash-dark or skin-bright pixels, then fit a robust parabola) and dark eyelash pixels.
  - Sizes are fractions of the image size and thresholds are percentiles, so the same code runs on webcam eye crops.
  - Results go to `results/segmentation/index.csv`; overlays are optional PNG debug output in `results/debug/`, kept apart from the data.
- **Where:** `iris/segment.py`, `tests/test_segment.py`, `README.md`.
- **Why:** the iris region has to be found and cleaned before any template can carry identity ([4] is fixed in S4 on top of this).
- **Result:** 2639/2639 CASIA images segment ok. Iris radius 85–122 px (median 106), the expected range, where the prototype's circles had a median of about 45 px (the pupil). 30 random overlays reviewed by eye: all correct.

## S4. Normalization + iris code
- **Wrong:**
  - [4] The features were 8 global statistics over the whole eye image: no unwrapping, no mask, no binary code. They carried almost no identity (EER 15.6%).
  - [9] The Gabor kernel was hard-coded and never validated.
  - [11] The prototype scripts did their work at import time, and there was no single entry point.
- **Fix:** a real iris template (Daugman rubber sheet + log-Gabor phase code), plus one pipeline command. The prototype scripts are removed.
- **How:**
  - Normalization: for each angle, interpolate between the point on the pupil circle and the point on the iris circle, so non-concentric circles are handled. Sampling gives a 64×512 strip. The noise mask is unwrapped the same way, so a head tilt becomes a column shift.
  - Encoding: masked samples are filled with the row mean, then each row is filtered with a 1-D log-Gabor in the frequency domain (the angle wraps around, so the FFT is exact). The signs of the real and imaginary parts give 2 bits per sample. The code is subsampled to 16×256×2 bits. Bits are invalid where the sample is masked or the response is near zero (fragile bits).
  - CLAHE is applied to the image being unwrapped, not to the one being segmented. This differs from the backlog's arrow order (CLAHE → segment) on purpose: S3's 100% segmentation was validated on raw images.
  - Matching: codes are packed into uint64 words per angular column, so a rotation is a roll and the Hamming distance is `np.bitwise_count`. 1M pairs × 17 shifts take about 2 minutes.
  - Parameters (wavelength 24, sigma/f0 0.5, ±8 shifts) were chosen once, up front, and the first run was kept. They were not tuned on CASIA, so the result is not fitted to the test set.
- **Where:** `iris/normalize.py`, `iris/encode.py`, `iris/pipeline.py`, `iris/match.py`, `iris/evaluate.py`, `tests/test_template.py`, `README.md`. Removed: `preprocessing/`, `segmentation/`, `feature_extraction/`, `main.py`.
- **Why:** identity is in the local phase of the iris texture. Only a normalized, masked, binary code captures it in a form that can be compared bit by bit.
- **Result:** the same harness and pairs as S2:

  | Features | EER | FRR@FAR=1% | FRR@FAR=0.1% | d′ | Rank-1 |
  |---|---|---|---|---|---|
  | legacy 8-dim (S2) | 15.6% | 54.0% | 81.4% | 1.85 | 26.5% |
  | iris code (S4) | **1.14%** | 1.19% | 1.69% | 4.65 | **97.4%** |

  The genuine mean HD is 0.29 and the impostor mean HD is 0.48.

## S5. Enrollment database + 1:N identification
- **Wrong:**
  - [1] Nothing decided "same person / different person": `recognition/` was empty, there was no store of enrolled people and no way to say "not registered".
  - The plan's stretch goal (an enroll/verify demo, §3 Phase 5) had no back end.
- **Fix:** an enrollment database with open-set 1:N identification, the back end for the register and identify screens.
- **How:**
  - Store: `db/users.json` (UTF-8, so Arabic names work) plus one `.npz` template file per capture and an optional PNG thumbnail, in a folder named by a random user id. The gallery is packed into uint64 words once, when the database is loaded or changed.
  - Enrollment needs at least 3 good captures (≥ 25% valid bits) for each eye it is given. One eye is enough, because 103 of the 249 CASIA subjects have only one eye, and on a webcam one eye may be hidden.
  - Identification: each probe eye is matched only against the same eye of every user (L and R are different irises), with ±8 column shifts. Each user keeps their best template per eye, the two eyes are averaged when both are present, and the lowest score wins. The result carries the distance and the best candidate even when it is unknown.
  - Threshold: the verification EER threshold (0.45) is far too loose for 1:N. Each probe is compared with hundreds of templates, so a per-comparison 1% false accept rate becomes about 87% open-set false accepts. 0.40 was set in the code before the first simulation run and checked against the enrolled half only (impostor scores with the probe's own user removed). There, the 0.1% and 1% open-set false accept points are 0.413 and 0.422: ten times the false accepts over 0.009 of distance, so 0.40 keeps a margin just below the 0.1% point. It was not tuned on the half the false accept rate is reported on.
- **Where:** `iris/database.py`, `tests/test_database.py`, `README.md`.
- **Why:** the live app has to name an enrolled person and also say "not registered", so it needs a store and a calibrated reject decision, not just a nearest neighbour.
- **Result:** CASIA simulation, seed 0, half the subjects enrolled (112 users, 537 templates), threshold 0.40:

  | Probe | Rank-1 | Correct identify | False reject | Misidentify | False accept (unenrolled) |
  |---|---|---|---|---|---|
  | one eye (823 known / 1239 unknown) | 99.8% | 99.3% | 0.7% | 0.0% | 0.0% |
  | both eyes fused (326 / 428) | 100% | 100% | 0.0% | 0.0% | 0.0% |

  Seeds 1 and 2 give a one-eye false accept rate of 0.08% and 0.15%.


## S6. Live camera pipeline
- **Wrong:**
  - The plan's live demo (§3 Phase 5) had no capture side: nothing turned a webcam frame into an iris template.
  - [6] On webcam crops, eyelids and skin entered the mask, and with dark irises in visible light the pupil edge is often invisible, so `segment()` failed or mislabelled half the iris as eyelashes.
  - [9] Webcam parameters (camera index, crop size, grey channel, gate thresholds) had no home.
- **Fix:** `iris/camera.py`, a frame → landmarks → eye crop → quality gate → template pipeline with a K-frame vote, and a seeded mode in `segment()`.
- **How:**
  - MediaPipe Face Landmarker gives 478 landmarks including the iris circle and eyelid contours. It runs on a 640 px copy; the eye is cut from the full-resolution frame as a square 2.6× the iris radius, so the iris fills the crop the way `segment()` expects (radius ≈ 0.38 of the side).
  - Grey channel decided experimentally: on 232 ungated crops of the user at 25–40 cm, the red channel segmented and encoded 43% and luminance 17% (melanin absorbs less red light, so a dark iris shows more texture).
  - Quality gate from landmarks plus one image measure: iris radius, eye openness, frame-to-frame iris motion, and Laplacian variance measured at native resolution (on the upscaled crop every eye looked blurred, about 2.4).
  - Seeded segmentation: the iris is searched within ±15% of the landmark circle (±25% let it jump to the skin edge), then the pupil inside it. If no pupil is found it is assumed concentric, and the lash threshold uses the darkest 1% of the crop instead of the pupil interior. The noise mask is clipped to the eyelid contour, eroded by 8% of the iris radius.
  - L/R are the subject's anatomical eyes (CASIA naming), assuming unmirrored frames.
  - Camera: `--camera`, then `IRIS_CAMERA`, then config, then auto-detect (largest working camera, blank virtual cameras skipped; `CAP_DSHOW` only on Windows).
- **Where:** `iris/camera.py`, `iris/segment.py`, `iris/pipeline.py`, `iris/config.py`, `requirements.txt`, `.gitignore`, `tests/test_camera.py`, `README.md`.
- **Why:** a 1080p webcam shows the iris at about 15–28 px radius in visible light, far from CASIA's near-infrared 100 px. Landmarks locate the eye and iris reliably, so they seed the classical segmentation instead of replacing it, and the gate plus vote throw away the many bad frames instead of trusting any single one.
- **Result:** 2.4 good frames/s at 25–40 cm while the CPU was also rebuilding CASIA (5.7/s without that load); 11 of 12 random overlays correct by eye. CASIA results are unchanged (EER 1.14%, rank-1 97.4%), because unseeded segmentation follows the same code path.


## S7. Local web app
- **Wrong:** the project had no user interface: the live pipeline only had an OpenCV debug window, with no way to register people, list or delete them, or change settings.
- **Fix:** `python -m iris.app` (or `run.bat` / `run.sh`), a FastAPI server with a browser front end on 127.0.0.1.
- **How:**
  - One worker thread owns the camera, the face tracker and the K-frame vote (`iris.camera.LivePipeline`, now shared with the CLI). The page polls `/api/state` four times a second and streams `/video.mjpg`.
  - Screens: Live (video, guidance, quality-gate meters, match-distance chart, decision log, eye crops with segmentation and strip, result card), Register (automatic shots, at least 0.4 s apart, up to 5 per eye), Users, Settings (camera, threshold).
  - The layout is a fixed grid, so nothing resizes when captures arrive. The look is dark glass, Apple-style.
  - The camera is released 10 s after the last page closes. A second launch only reopens the browser.
  - `iris.record` saves face crops and landmarks for offline experiments.
- **Where:** `iris/app.py`, `iris/web/`, `iris/camera.py`, `iris/record.py`, `iris/periocular.py` (started), `run.bat`, `run.sh`, `requirements.txt`, `tests/test_app.py`, `README.md`.
- **Why:** the camera and pipeline stay in Python, and the browser gives a richer interface than an OpenCV window, with no extra install.
- **Result:**
  - The first live check found that the user was never recognised: the iris code is at chance level on this webcam. S7a added the face matcher.
  - Acceptance check (2026-12-15), on a scratch database, with recorded sessions played as the camera:
    - The unregistered user was offered registration. The guided capture took 5 + 5 iris shots and 10 face shots, and the user was saved.
    - A second session of the user gave User in 132 of 132 live results.
    - The second person was Not registered in 143 of 143 results, offered registration, and kept quiet by the cooldown after Dismiss.


## S7a. Webcam matchers and session analysis
- **Wrong:** [1] (no working recognition, now on the live side) and [4] (features without identity): on webcam crops the iris code is at chance level. The same eye across sessions and the left eye against the right both score about 0.46 (d' ≈ 0). The app had one matcher, so it could never recognise anyone. Registration kept only iris templates, so no other method could be tried on enrolled people.
- **Fix:** three pluggable matchers (iris code, eye region, face embedding) and an Analysis page that records a session and scores it with all three.
- **How:**
  - `iris/matchers.py`: every matcher turns a shot (image + 478 landmarks) into per-part features and has a batch distance. `Gallery` keeps the best shot per user and part and averages the parts, the same rule as `iris.database`.
  - Eye region: the crop is aligned on the eye corners, and the eye opening (lid contour, dilated 5 px) is masked. It holds the iris, which carries no identity at this size, and the gaze, which changes. Uniform LBP histograms skip the masked pixels. HOG sees the opening filled with the surrounding grey. The two are concatenated with equal weight, so 1 − cosine is their mean distance.
  - Face: SFace on the YuNet-aligned face. When YuNet misses, its five points come from the MediaPipe landmarks.
  - The database keeps raw shots (face crop + landmarks) per user and builds each matcher's gallery on first use. Registration collects 10 raw shots 0.5 s apart alongside the iris shots. A person can also be enrolled from a recorded session.
  - `iris/session.py`: per-session feature cache, cross-session evaluation (each session enrolled as a one-user gallery of 10 frames, the threshold fitted on one fold and reported on the other), and per-session analysis against the database (distance per user per frame, decisions, share, 3-frame vote, sample images) saved as `analysis.json` next to the session.
  - Recorded frames are a quarter second apart, so the motion check of the quality gate is skipped offline (`check_motion=False`).
  - App: matcher choice and per-matcher thresholds in Settings, and an Analysis page (record, analyse in a background thread with its own database copy, report, enroll from session). The eye and face matchers vote at most 4 times a second, the recording rate.
  - Analysis features are cached per session and matcher with a version string, so a changed matcher recomputes them. Live probes use the same face-box crop as registration and recordings. Decisions show "uncalibrated" until sessions of two different people exist.
  - The first Analysis report was too busy (three cards of plots, four sample frames with eight images each). It now answers one question, "who is this, and do the matchers agree?": one sentence, one row per matcher (answer, share of frames agreeing, closest distance against the limit), details folded under each row, and one sample frame.
- **Where:** `iris/matchers.py`, `iris/periocular.py`, `iris/session.py`, `iris/database.py`, `iris/camera.py`, `iris/record.py`, `iris/app.py`, `iris/web/`, `tests/test_matchers.py`, `tests/test_app.py`, `README.md`.
- **Why:** only the laptop's RGB camera is available, and it cannot resolve iris texture. The eye region and face are resolved, so they can carry identity at this distance. The iris matcher stays, so all three can be compared on the same frames and the report can say which one works and by how much.
- **Result so far:** within one session of the user (first half enrolled, second half probed): eye region distance 0.089 ± 0.017, face 0.101 ± 0.059, iris 0.414 ± 0.019 (37 of 84 frames usable). Across three sessions of the user (`python -m iris.session --evaluate`; each session enrolled as a 10-frame gallery and probed by the other two): eye region 0.100 ± 0.021 (max 0.211, 738 scores, all frames usable), face 0.154 ± 0.065 (max 0.463, 738), iris 0.417 ± 0.019 (max 0.465, 320; 160 of 369 frames usable). There are still no impostor scores, so EER and false-accept rate wait for a session of a second person.
- **Calibration** (2026-12-14, after a session of a second person was recorded):
  - Wrong:
    - The live decider defaulted to the iris code, which is at chance level on a webcam.
    - The eye region's 0.25 and the face's 0.60 were guesses.
    - The S11 check showed the eye region accepting a stranger.
  - Fix:
    - The face matcher decides by default, at 0.68 (`Settings.matcher`, `FaceMatcher.default_threshold`).
    - The eye region's default is its EER point, 0.13. It is shown but does not decide.
    - The How it works page draws the second person's distances in red and states each matcher's EER.
  - How: `python -m iris.session --evaluate --out results/eval/webcam.json` on 7 sessions (the user in 6, a second person in 1). Each session is enrolled as a 10-frame gallery and probed by the others. The threshold is fitted on one fold and tested on the other.
  - Where: `iris/matchers.py`, `iris/app.py`, `iris/explain.py`, `iris/web/explain/` (`index.html`, `explain.js`, `data.js`), `tests/test_app.py`, `README.md`.
  - Why: a threshold needs impostor scores. With them, one matcher clearly separates people and two do not.
  - Result:

    | Matcher | Genuine | Impostor | EER | d′ | At the chosen threshold |
    |---|---|---|---|---|---|
    | iris | 0.426 ± 0.023 (n 1,050) | 0.422 ± 0.021 (n 588) | 52.6% | 0.14 | 0.40: FAR 12.8%, FRR 87.1% |
    | eye region | 0.124 ± 0.023 (n 2,705) | 0.144 ± 0.026 (n 1,021) | 35.0% | 0.83 | 0.13: FAR 29.7%, FRR 39.5% (the old 0.25: FAR 99.1%) |
    | face | 0.276 ± 0.144 (n 2,705) | 0.817 ± 0.077 (n 1,021) | 2.4% | 4.68 | 0.68: FAR 1.6%, FRR 2.8% |

    - Face, held-out folds: fitted at 0.703, FAR 3.3% (n 240) and FRR 1.4% (n 1,383); fitted at 0.660, FAR 1.2% (n 781) and FRR 4.0% (n 1,322).
    - These FARs are preliminary: the impostor side is one person in one session (80 frames).
    - Live check through the app, on a temporary database holding only the user (enrolled from session 2026-12-12 20:06), with sessions played as the camera (`DemoSource`):
      - two other sessions of the user: A in 93 of 93 and 96 of 96 results;
      - the second person: Not registered in 96 of 96.
    - The thresholds now count as calibrated: two people are recorded, so the "uncalibrated" label is gone.
    - The local `db/settings.json` was switched to face / 0.68.
    - `pytest -q` passes 78 of 78. A new test covers the defaults; the app tests pin the iris matcher, which their fake pipeline produces.

## S10. Project explainer page
- **Wrong:** no `IMPROVEMENT_PLAN.md` §2 defect; this is new work. The project could only be understood by reading the code and this log. There was nothing a person without a programming background could read, and nothing to present from.
- **Fix:** a "How it works" page (`iris/web/explain/`), built from the project's result files by `python -m iris.explain`, served by the app at `/explain/` and also working offline from the file.
- **How:**
  - `iris/explain.py` reads `results/eval/iriscode/{metrics,curves}.json`, `results/eval/legacy/metrics.json`, `results/eval/identify_sim.json`, `results/segmentation/index.csv`, `results/eval/webcam.json` and the landmark files of the recorded sessions (numbers only). It writes `data.js` (`window.EXPLAIN = ...`, since a page opened from disk cannot fetch JSON) and the pictures. A missing input keeps the previous values.
  - `iris.evaluate` also writes `curves.json` (histogram counts in 0.01 bins and FAR/FRR every 0.005), so the page draws its own charts.
  - Pipeline pictures come from running a stock portrait through the real webcam path (landmarks, crop, gate, seeded segmentation, strip, code, eye region), and a close-up stock eye through the CASIA path. The stage bar uses times measured on the same frame. The "webcam" picture is the same eye shrunk to a 14 px iris radius.
  - `iris.app --demo FILE` plays a photo or video in place of the camera (`camera.DemoSource`), and `--db`/`--rec` point the app at a separate database. The six app screenshots were taken that way, with the stock person registered and recorded, so no real user appears.
  - Design: one motif, the circle the segmentation draws (photos, buttons, bullets and the footer mark are circles). Mint stands for "same eye" and pink for "different eye" everywhere. Fonts are local (OFL).
  - The K-frame vote chart shows 16 real frames of a recorded session (gate failures, answers, the voted decision), with users reduced to letters.
  - GitHub Pages publishes the folder at https://morsyadham.github.io/Iris_Recognition_System/ (`.github/workflows/pages.yml`, on pushes that change it); the README links it.
  - The recording-label placeholder in the app no longer shows a real name.
- **Where:** `iris/explain.py`, `iris/evaluate.py`, `iris/camera.py`, `iris/app.py`, `iris/record.py`, `iris/web/index.html`, `iris/web/explain/`, `.github/workflows/pages.yml`, `tests/test_explain.py`, `README.md`.
- **Why:** the page is also the presentation deck, so the numbers must stay true when the results change. A build step from result files does that, where hand-typed numbers would go stale. CASIA's licence forbids redistributing its images and the backlog forbids team faces, so every picture of a person is a credited stock photo.
- **Result:** the page passes the design inspector at 1440, 768 and 390 px with 0 FAIL. It shows CASIA EER 1.14%, rank-1 97.4% and d′ 4.65, against the prototype's EER 15.6%. With the current five webcam sessions of one person (`python -m iris.session --evaluate --out results/eval/webcam.json`), genuine distances are: iris 0.424 ± 0.023 (206 of 498 frames usable), eye region 0.118 ± 0.022, face 0.214 ± 0.092. The median webcam iris radius is 17.3 px, against 107 px on CASIA. `pytest -q` passes 69 of 69.

## S11. Upload mode and registration shot counts
- **Wrong:** no `IMPROVEMENT_PLAN.md` §2 defect; this is new work. People could only be registered and identified through the live camera, and the shots a registration keeps were fixed at 5 per eye and 10 face shots.
- **Fix:**
  - A Live / Upload switch on the Live page. Upload identifies photos and videos, or registers a person from them.
  - Settings for the iris shots per eye (3–20) and the face shots (3–40). Live, upload and session registration all use them.
- **How:**
  - `iris/upload.py` reads an upload: it decodes photos from memory and scales them to a long side of at most 1920 px. Videos go through a temporary file and are sampled at 4 frames a second (at most 40, spread over a longer clip).
  - Each frame gets the camera's processing: a separate MediaPipe tracker in image mode (`FaceTracker(video=False)`), `process_frame` with the motion check off, and the face-box crop for the eye-region and face matchers. Every matcher then scores it against the database.
  - A photo is decided by its single frame. A video is decided by the live 3-frame vote (the most frequent decision).
  - The body of `POST /api/upload?filename=` is the raw file, so no multipart dependency is needed. The analysis runs in a worker thread and is kept in memory (the last 24) for its images (`/api/upload/{id}/{eye}/{kind}.jpg`) and for `POST /api/upload/register {name, ids}`. That call pools the good iris shots and face shots of the chosen uploads and spreads them to the Settings counts.
  - Type and size limits come from `/api/upload/limits`, and the page shows them beside the field. In Upload mode the page polls with `touch=0`, so the camera is released.
- **Where:** `iris/upload.py`, `iris/app.py`, `iris/camera.py`, `iris/session.py`, `iris/web/index.html`, `iris/web/app.js`, `iris/web/app.css`, `tests/test_app.py`, `README.md`.
- **Why:** registering and testing from files needs no second person in front of the camera, and the same files can be replayed. Reusing the camera's functions means an uploaded user is stored exactly like a live one.
- **Result so far:**
  - `pytest -q` passes 73 of 73. The new upload tests use a fake tracker and cover rejected types and sizes, gate reasons, identify and register from photos and from an MJPG video, and the shot counts in live and upload registration.
  - Real check on a temporary database, with photos and videos made from the user's five recorded sessions:
    - User A was registered from 8 photos of session 1 (L 3, R 5 iris shots, 8 face shots; the rejected photos listed "blurry" and "seg:occluded"). A was identified from a photo of session 2 (eye region 0.083, face 0.140) and from a 40-frame video of session 3 (eye 0.110, face 0.149).
    - User B was registered from a video of session 4 (5 + 5 iris shots, 10 face shots). B was identified from a photo of session 2 (eye 0.132, face 0.157) and a video of session 5 (eye 0.130, face 0.147).
    - The iris code identified nobody, as expected at webcam resolution (0.44).
    - The stock portrait of a stranger is Not registered by the face matcher (0.98–1.01) but accepted by the eye-region matcher at its uncalibrated 0.25 (0.15–0.18): a false accept that S7a's calibration with a second person has to fix.
- **Several people at once** (user report: the app could only detect one person at a time):
  - Wrong: the face tracker was set to one face (`num_faces=1`), and the vote, the result card and registration each held a single person.
  - Fix: up to `MAX_FACES = 4` faces, live and in uploads.
  - `FaceTracker.detect_all` returns every face, largest first.
  - `camera.Tracks` keeps each face on its track across frames: the nearest face center that moved less than 0.6 face widths, otherwise a new track. A track unseen for 2 s is dropped. Each track has its own `Voter` and motion-check geometry.
  - `LivePipeline.steps()` returns one `Step` per face. `step()` keeps the largest face for the CLI.
  - The app identifies every face, using the eye-region and face matchers at 4 frames a second per face.
    - The video draws a labelled box per face when more than one is in view.
    - `POST /api/focus` (a click on the video) chooses the face the side panels and the register prompt follow.
    - Registration is bound to the clicked face and takes no shots from anyone else. If that face is lost and exactly one face is in view, that face continues the registration.
  - Uploads group faces into people. In a video, a face is followed across frames with the same `Tracks`.
    - Each person gets their own result, panels and vote.
    - The shown frame boxes each person with their number and answer.
    - Registering from a file that shows several people needs the face picked (`ids` as `<upload>:<person>`).
  - Result: `pytest -q` passes 75 of 75, with new tests for a live frame with two people (each identified, click to switch, register one while the other stays in view) and for a group photo and a group video.
  - Real check: a picture of the user next to the stock portrait.
    - Upload: person 1 was identified as the user (face 0.114, eye region 0.082), and person 2 was reported Not registered by the face matcher (0.918). In a 24-frame two-person video, each person was voted on separately (22 decisions each: the user, and Not registered).
    - Played as the live camera (`--demo`): both faces were labelled, a click on the portrait switched the result card to Not registered with the register prompt, and registration was bound to that face.
  - A bug found on the way: a frame being processed overwrote a click's focus. Fixed.
- **All three matchers on every face, with percentages** (user request: show every matcher's answer with a percentage, say which one decides, and improve the result display):
  - Wrong: live, only the Settings matcher scored a face. The others were invisible, and the result card did not say which matcher had decided.
  - Fix:
    - `Engine._score_face` scores every face with every live matcher, each with its own vote per face and matcher. The iris code scores every frame with a good eye; the eye region and face score 4 times a second.
    - The Settings matcher's vote still makes the decision.
    - `state.matchers` gives, for the face being followed, each matcher's answer, confidence, vote distance, latest distance and threshold, and whether it decides. A matcher whose model fails to load is reported as unavailable instead of stopping the worker.
  - Display:
    - A new "All three matchers" panel: one row per matcher with the answer, a confidence bar and %, and "distance d ≤/> threshold". The deciding row is highlighted and tagged "decides".
    - The result card says "Decided by <matcher>".
    - Every face, including a single one, gets a box labelled with name, % and deciding matcher (for example "A 100% - Face"), or "Not registered - Face".
    - Upload cards use the same table for each person.
  - Result: `pytest -q` passes 76 of 76; the new tests cover the per-face matcher table and an unavailable matcher.
  - With the two-person demo picture:
    - The user's face showed eye region A 100% and face A 100%; iris was still identifying (no iris shots enrolled).
    - Clicking the stock portrait switched the panels to it: face Not registered 0% (decides), iris Not registered 0%, but eye region A 91%. The table now shows the eye-region matcher's false accept directly.
- **Layout, label speed and the result card** (user report: the page had to be scrolled, the controls were inconvenient, the box labels were slow and stayed wrong until a click, and the result card looked bad):
  - Wrong:
    - The matcher panel added a row to a fixed grid that was already full, so the page was 985 px tall in an 863 px window.
    - A face's label changed only when its 3-frame vote agreed on someone new. When a different person stepped into the same place (same track), or the votes kept disagreeing, the old name stayed on screen.
    - Before the first decision the label said only "Identifying...".
    - The page held each decision for at least 3 s.
    - All three matchers ran four times a second on every face, which slowed the frame rate.
  - Fix:
    - Votes and labels:
      - A decision that `STALE_FRAMES = 2` frames in a row contradict is dropped.
      - A face unseen for more than `REACQUIRE_S = 1 s` starts its votes over.
      - Until a vote decides, the label shows the deciding matcher's answer for the latest frame with a question mark (`state.faces[].tentative`).
      - The card's minimum hold is 0.8 s.
      - Matchers that don't decide score every 0.5 s; the deciding one still scores every 0.25 s.
    - Layout: one result panel holds the answer, the people in view and the matcher table. The grid is the video plus that panel, with the gate, distance chart and eyes in the bottom row. The "latest good capture" panel was removed (its image still feeds the blurred backdrop).
    - Result card: round photo with a green ring, an "Identified" or "Not registered" kicker with a coloured dot, the name, "Decided by <matcher> · 3 frames", and the confidence ring; the distance sits below a rule.
    - Controls: a chip per person in view (name with %, Not registered, or a tentative answer). A click on a chip follows that person, or picks who to register (`POST /api/focus {track}`). Clicking the face on the video still works.
  - Result:
    - `pytest -q` passes 77 of 77. A new test covers a different person on the same track: the old name holds for 1 frame, is dropped after 2, the tentative answer shows meanwhile, and the 3rd frame decides.
    - Demo (1482 × 863 window, two faces): no scrolling (page height 863 = window).
    - Clicking the stranger's chip showed Not registered with the register prompt. Register then collected only that face while the user's face stayed labelled "A 100% - Face".
- **Acceptance check** (2026-12-15). Recorded sessions of two real people (the user in 6 sessions, a second person in 1 session of 80 frames) were turned into photos, videos and side-by-side group pictures. `Engine` ran with the real tracker and matchers on a scratch database. The face matcher decided at 0.68, and Settings were set to 7 iris shots per eye and 12 face shots.
  - Registration:
    - The user was registered from 10 photos of one session: R 4 iris shots (L had fewer than 3 good shots and was dropped) and 10 face shots. Both counts are capped by what passed the gate, below the 7 and 12 asked for.
    - The second person was registered from a video of frames 0–29 of their session: L 7, R 7 iris shots and 12 face shots, exactly the Settings counts. The frames that failed the gate were listed (blurry, eye_closed, seg:occluded).
  - Not registered: before their registration, a photo of the second person was Not registered (face 0.872), and so was a 20-frame video (0.883).
  - Identified from uploads (face distance; the photos and videos are from other sessions than the registration):
    - User: from a photo, at 0.136; from a 40-frame video, at 0.223.
    - Second person: from a photo, at 0.203; from a 20-frame video, at 0.307. These come from later frames of the same session, since only one session of them exists, so it is a weaker test.
  - Two people at once, both registered:
    - A group photo identified each person (second person 0.114, user 0.132).
    - A 30-frame group video gave each person their own vote (0.243 and 0.265).
  - Live, with recordings played as the camera (`DemoSource`, about 25 s each):
    - The second person: Second in 96 of 96 results.
    - The user, session 2026-12-12 21:31: User in 93 of 93.
    - The user, session 2026-12-13 19:40 (21 frames, looped): User in 52 of 62 results and Not registered in 10. One frame scores 0.797 and keeps recurring in the loop. This session's other frames score 0.44–0.52, well above the user's usual 0.1–0.3.
    - The two-person group clip: track 1 User in 96 of 96, track 2 Second in 96 of 96, at the same time.
  - The iris code identified nobody in uploads (0.38–0.49), as expected at webcam resolution.
  - `pytest -q` passes 78 of 78.
  - Caveat: the live legs replay recorded webcam frames, as in S7a, not people sitting at the camera. The faces used are not committed.


## S12. How it works page as a scroll story
- **Wrong:**
  - The first rebuild (dark cinematic scenes, round crops) did not read as a guide.
  - The second (a study guide with one walkthrough) was still a long page read by scrolling up and down. Its columns were off-centre, and its chart boxes did not match their neighbours' heights.
- **Fix:**
  - After the split hero and the contents, the page tells one story in five pinned scenes: the idea, one photo through every step, why these methods, how well it works (and how the app says "nobody"), and the webcam problem.
  - In each scene the picture on a square stage changes beat by beat as you scroll, while the words beside it explain what happens and why.
  - A dimming scrim with a bright window, and a bobbing blue label, glide to the part of the picture to look at: the pupil, the eyelid that is thrown out, the masked bits, the same-eye dip, the 0.40 line.
  - The story ends with the line to drag yourself, the app's screens and the glossary, each centred.
- **How:**
  - One scene engine reads each scene's beats from a plain list (shown as is without script or with reduced motion) and builds the words, the step bar and the pointer.
  - Layers fade by beat ranges, and the idea's eye zooms into its fibres.
  - Per-scene moves: the walkthrough's camera zooms down to the eye and the canvas unrolls the ring; the method bars grow and the distance curves draw themselves; the result numbers count up, the line slides from 0.40 to 0.32 to 0.45 with live error rates, and a recorded session plays frame by frame.
  - The window is a `clip-path` polygon with an even-odd hole, so it moves smoothly. Native scroll only. The bar marks the scene you are in.
- **Where:** `iris/web/explain/index.html`, `explain.css`, `explain.js`.
- **Why:** the reader should be told a story and shown where to look, not handed a document.
- **Result:**
  - Design inspector: 0 FAIL at 1440/768/390. Five warnings are defended:
    - five scenes, and scenes taking 29 of the 40 screens, were asked for;
    - the hero's hidden coloured copy doubles its word count;
    - no honest video exists;
    - the 23/43 px margins at 768 come from the hero's wrapped sentence.
  - The scene checker passes on desktop, phone and reduced motion.
  - `pytest -q`: 77 passed.
