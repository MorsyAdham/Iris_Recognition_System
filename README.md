# Iris Recognition System

Biometric identification from iris texture, using OpenCV and NumPy. The project has two parts:

1. **The algorithm.** It segments the iris, normalizes it (rubber sheet), encodes it as a binary iris code and matches by Hamming distance. Accuracy is validated on CASIA-Iris-Interval.
2. **A live local app.** It watches the webcam, detects a face, captures and crops the eyes, and identifies the person. If the person is unknown, it offers to register them.

**How it works, explained for everyone:** https://morsyadham.github.io/Iris_Recognition_System/. The pipeline with real pictures, why each method was chosen, and the results as charts. The same page is in `iris/web/explain/` and in the app.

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

## Live camera

`iris/camera.py` turns webcam frames into iris templates:

1. A capture thread keeps the newest frame at the camera's highest resolution. The camera is auto-detected: blank virtual cameras are skipped and the largest working one wins. Override it with `--camera N` or the `IRIS_CAMERA` environment variable.
2. MediaPipe Face Landmarker (478 landmarks, iris included) runs on a 640 px wide copy. Its model (3.7 MB, Apache 2.0) is downloaded into `models/` (gitignored) on first run.
3. Each eye is cut from the full frame as a square 2.6× the landmark iris radius, so the iris fills the crop the way `segment()` expects. The crop is resized to 280 px and converted to grey using the **red channel**, which segments better than luminance (43% vs 17% of ungated crops).
4. Quality gate: iris radius ≥ 12 px, sharpness (Laplacian variance at native resolution) ≥ 60, eye openness (lid gap / eye width) ≥ 0.20, and iris movement since the last frame ≤ 0.12 of its radius.
5. Eyes that pass are segmented with the landmark iris circle as a seed. If no pupil edge is visible (dark iris in visible light), the pupil is assumed concentric. The noise mask is clipped to the eyelid contour from the landmarks before normalizing and encoding.
6. `Voter` gives a result (a user, or not registered) only after K = 3 consecutive good frames agree.

```
.venv\Scripts\python -m iris.camera --debug          # live window: crops, overlays, scores, captures/s
.venv\Scripts\python -m iris.camera --seconds 30 --save   # headless rate check; good crops go to captures/
```

L and R are the subject's own eyes, assuming the camera delivers unmirrored frames (as OpenCV does). At 25–40 cm a 1080p webcam shows an iris radius of about 18–25 px, so the webcam threshold still needs calibrating on webcam data (S8).

## The app

Double-click `run.bat` (Windows), or run `./run.sh` (macOS/Linux). Either one starts the app and opens http://127.0.0.1:8000 in the browser; launching it again while it runs only reopens the page. Close the console window (or press Ctrl+C) to stop it. The same from a terminal:

```
.venv\Scripts\python -m iris.app
```

Options: `--camera N`, `--port P`, `--no-browser`, `--demo FILE` (play a photo or video instead of the camera), `--db DIR` and `--rec DIR` (a separate database and sessions folder, for demonstrations). The app runs without the CASIA dataset; it needs a webcam (or `--demo`) and, on the first run only, the network to fetch the face model.

- **Live**: the mirrored video with the iris circles and a distance guide ("Move closer", with the iris radius against the 12 px minimum). The side panel shows each eye's crop, segmentation overlay and unwrapped strip, then the result: a name with its Hamming distance and confidence, or **Not registered**. Confidence maps the distance linearly from 0.50 (two unrelated irises, half the bits differ) = 0% to 0.25 = 100%.
- **All three matchers at once**: every face is scored by the iris code, the eye region and the face matcher, each with its own 3-frame vote. The result panel shows the decision (photo, name, confidence ring, "Decided by ..."), a chip per person when several are in view, and "All three matchers": each one's answer, confidence (%) and distance against its threshold, for the face being followed. The matcher chosen in Settings is marked **decides**; it gives the result card ("Decided by ...") and the label on the video. A matcher whose model cannot load is shown as unavailable. Upload cards show the same table per person.
- **Several people**: up to 4 faces are followed at once, each with its own vote. Every face gets a labelled box on the video: the name with its confidence and the deciding matcher, or Not registered. Before the vote decides, the label shows the latest frame's answer with a question mark ("A? 80%"). A decision that two frames in a row contradict is dropped, so a new person in the same place is never shown under the old name. Click a face, or its chip in the result panel, to make the panels follow it. Registration takes shots only from the face that was clicked, and a click picks another face. If that face leaves and one face remains, that face continues the registration.
- **Upload** (the Live / Upload switch on the Live page): drop or pick photos (JPEG, PNG, BMP, WebP, up to 20 MB) or videos (MP4, MOV, AVI, WebM, MKV, up to 200 MB). Each file goes through the camera's steps (landmarks, eye crops, gate without the motion check, segmentation, every matcher) and gets a card with a section per person (group photos and videos give one result per face): the eye crops, segmentation, strip, result and each matcher's answer. A video is sampled at 4 frames a second (at most 40 frames, spread over a longer clip) and decided by the live 3-frame vote. In **Register** mode the ticked faces are pooled into one new user (a file showing one person is ticked by default); frames that fail the gate are listed with the reason. The camera is released while Upload is open, so it works without one.
- **Register**: an unknown person is offered "Register this person?". "Not now" silences the prompt for 30 s, and the prompt returns for the next person once the face has left. Registration takes shots automatically, at least 0.4 s apart, up to 5 per eye (set in Settings). The name field opens once one eye has 3 good shots; an eye with fewer than 3 is left out of the saved record.
- **Users**: the registered people with their face thumbnail, iris shots per eye and face shots. Delete asks for confirmation in the row.
- **Analysis**: record a session through the running camera (a name label and 5–120 s). The report opens with one sentence ("Face and eye region say this is Adham. Iris code says not registered.") and one row per matcher: its answer, the share of frames agreeing, and the closest person's distance against the limit. Each row unfolds to the distance to every registered person and the answer frame by frame. Below, one frame shows what each matcher looked at. "Register as this name" registers the recorded person.
- **How it works**: the project explained for readers with no programming background (`iris/web/explain/`, at `/explain/`). It also opens straight from `iris/web/explain/index.html`, offline.
- **Settings**: the camera index (auto-detect by default), the live matcher and its threshold (default: face at 0.68), and the shots a registration keeps (iris shots per eye, 3–20, default 5; face shots, 3–40, default 10), saved in `db/settings.json`.

One worker thread owns the camera, the face tracker and the vote. The web page polls `/api/state` four times a second and streams `/video.mjpg`. The server listens on 127.0.0.1 only, and enrolled templates stay in `db/` (gitignored).

## How it works page

`iris/web/explain/` is a static page: the pipeline step by step with real pictures, why each algorithm was chosen, the results as charts (with a threshold slider on the CASIA distances), the app's pages, the tools, and the limits. Every number and chart comes from `data.js`, which is built from the result files:

```
.venv\Scripts\python -m iris.evaluate --features iriscode            # also writes results/eval/iriscode/curves.json
.venv\Scripts\python -m iris.session --evaluate --out results/eval/webcam.json
.venv\Scripts\python -m iris.explain                                 # results -> iris/web/explain/data.js and img/
```

It is published at https://morsyadham.github.io/Iris_Recognition_System/ by `.github/workflows/pages.yml` on every push to `main` that changes it. A part whose result file is missing keeps its previous values, so the page also builds from a fresh clone. `data.js` and the pictures are committed. No CASIA image is shown (its licence forbids redistribution) and no person who recorded a session appears: the pipeline pictures and app screenshots come from a CC BY 2.0 stock portrait played to the app with `--demo` and a throwaway `--db`/`--rec`. Credits are on the page and in `img/stock/credits.json`.

## Webcam matchers

At webcam resolution the iris code carries almost no identity (a ~14 px iris radius in visible light: the same eye and a different eye both score about 0.46). The app therefore has three pluggable matchers (`iris/matchers.py`), and the Settings page picks the one that decides live:

| Matcher | Features | Distance |
|---|---|---|
| `iris` | the masked iris code from the CASIA pipeline, seeded by the landmarks | Hamming, ±8 code columns |
| `eye` | each eye region aligned on its corners, the eye opening masked; uniform-LBP grid histograms + HOG (`iris/periocular.py`) | 1 − cosine, both eyes averaged |
| `face` | OpenCV SFace embedding of the face aligned by the YuNet detector; both ONNX models (39 MB, from the OpenCV Zoo) are downloaded into `models/` on first use | 1 − cosine |

Calibration (`python -m iris.session --evaluate`, 7 sessions: the user in 6, a second person in 1; each session enrolled as a 10-frame gallery and probed by the others):

| Matcher | Genuine mean | Impostor mean | EER | d′ | Threshold | FAR / FRR at it |
|---|---|---|---|---|---|---|
| `iris` | 0.426 | 0.422 | 52.6% | 0.14 | 0.40 (CASIA) | 12.8% / 87.1% |
| `eye` | 0.124 | 0.144 | 35.0% | 0.83 | 0.13 (EER point) | 29.7% / 39.5% |
| `face` | 0.276 | 0.817 | **2.4%** | 4.68 | **0.68** (fitted per fold: 0.66, 0.70) | 1.6% / 2.8% |

Only the face matcher separates two people, so it decides by default; the other two are shown beside it. The impostor side is one person in one session (1,021 scores), so the false-accept rate is a first measurement.

Registration keeps 10 raw shots per person (face crop + landmarks in `db/users/<id>/raw/`), so every matcher can be recomputed. Users registered before raw shots were kept only work with the iris matcher.

Recorded sessions (`captures/rec/<label>/<time>/`, from the Analysis page or `python -m iris.record --label NAME`) are evaluated across sessions with:

```
.venv\Scripts\python -m iris.session --evaluate                   # every session; --split also halves each one
.venv\Scripts\python -m iris.session --enroll <session> --name N  # register a person from a session
```

Each session in turn is enrolled as a one-user gallery of 10 frames, and every frame of every other session is scored against it (genuine for the same label, impostor otherwise). The threshold is fitted on one fold of galleries and the false-accept and false-reject rates are reported on the other.

## Layout

- `iris/`: the package, containing shared config, Unicode-safe image I/O, the dataset index, segmentation (`segment.py`), rubber-sheet normalization (`normalize.py`), iris-code encoding (`encode.py`), the template pipeline (`pipeline.py`), template matching (`match.py`), the evaluation harness (`evaluate.py`), the enrollment database with 1:N identification (`database.py`), the live camera pipeline (`camera.py`), the webcam matchers (`matchers.py`, `periocular.py`), session recording and analysis (`record.py`, `session.py`) and the local web app (`app.py` with its page in `iris/web/`).
- The original prototype scripts were removed in S4. `git checkout prototype` shows them.
- `tests/`: the pytest suite.
