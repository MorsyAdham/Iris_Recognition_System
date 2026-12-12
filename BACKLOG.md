# Backlog

Work only the **top** item. When its acceptance check passes:
1. Move it to `BACKLOG_DONE.md` with the date and the verification result.
2. Add an entry to `CHANGES.md` (Wrong / Fix / How / Where / Why / Result, citing the `IMPROVEMENT_PLAN.md` defect numbers).
3. Commit (one commit per step) and push to `origin main`, so `git diff prototype HEAD` can show the full before/after.
4. Report, then wait for "start next in line".

Run every command from the repo root with `.venv\Scripts\python`.

**Portability rule (applies to every step).** The repo must work after a fresh `git clone` on someone else's laptop (Windows, macOS or Linux):
- Use relative paths via `iris.config` only. No machine-specific paths, no hard-coded camera index (make it configurable, with auto-detect as the default).
- Pin every dependency in `requirements.txt`, and only use packages that have wheels for the supported Python versions (3.11–3.14).
- Downloaded models (for example face detectors) are either fetched automatically on first run into a gitignored cache, or committed if their license allows and they are small.
- **The app must run without the CASIA dataset.** `data/` is only needed for `iris.evaluate` and the pipeline benchmarks. Tests that need it skip cleanly.

**Webcam limit.** CASIA images are near-infrared close-ups with an iris radius of about 100 px. A laptop RGB webcam (cam 0 is 1920×1080, cam 1 is 1280×720) gives a visible-light iris of roughly 15–40 px when the person sits close, and dark irises show little texture. CASIA EER proves the algorithm. The live app depends on getting the person close, a quality gate, several enrollment shots and a vote across several frames, with its threshold calibrated on webcam data.

---

## S7a. Webcam matchers + analysis page (inserted before S7's live check)
**Why:** the live test of S7 failed. On webcam iris crops the same eye scores 0.46 across sessions and the left eye against the right also 0.46 (d' about 0, with or without frame stacking, denoising or sharpening): at a ~14 px iris radius in visible light the iris code carries no identity. Only the laptop camera is available. Decision (user, 2026-12-12): add two matchers and compare all three.
- **Matchers**, pluggable, each scoring every frame against every enrolled user:
  1. iris code (existing);
  2. eye region (periocular), classical: aligned crop from the eye corners, uniform LBP grid histograms and HOG; mask the eye opening; fuse both eyes;
  3. face embedding: OpenCV's face recognizer (SFace) with its face detector; the model is downloaded on first run into `models/` (gitignored), like the landmark model.
- **Enrollment stores raw material** (face crop + landmarks per shot), so every matcher can be recomputed for existing users.
- **Analysis page** in the app: record a session through the running camera (same format as `iris.record`), process it in a background job, and show for that session: sample eye shots with their processing (crop, segmentation, strip; aligned eye region), the per-matcher distance distribution against each enrolled user, a per-frame decision timeline, the share of frames assigned to each user, and the final vote. "Enroll from this session" turns a recording into a user. Results are saved as JSON next to the session.
- Fit thresholds on one session, report on another. Decisions are labelled "uncalibrated" until a second person has been recorded.

**Accept:** a measured cross-session result on two people (the user in two sessions, a second person) for each matcher: genuine and impostor distributions, EER and the false-accept rate at the chosen threshold, recorded in `CHANGES.md`; the live app identifies the user and reports the second person as not registered.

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

## S9. Final before/after comparison
**Goal:** a report comparing the original prototype (tag `prototype`) with the finished system.
- `COMPARISON.md`: for each defect in `IMPROVEMENT_PLAN.md` §2, what was wrong, what fixed it, how, where (files and commits) and why, built from `CHANGES.md` and `git diff prototype HEAD`.
- A metrics table comparing the S2 baseline with the final CASIA and webcam results.
- A list of the removed legacy files and their replacements.

**Accept:** every defect in `IMPROVEMENT_PLAN.md` §2 is listed as fixed or explicitly deferred, and each one links to its commit.

## S10. Project explainer and presentation page
**Goal:** one page that presents the whole project well enough to stand on its own: someone with no programming background reads it without the author and understands what the system does, how, and why each choice was made. It is also the deck the project is presented from.
- Served by the app as a "How it works" page (a rail item) and also works opened straight from the file, offline. Load the `design-taste-frontend` skill (page mode, not app-screen) before building.
- Flow, in order:
  1. The problem and the idea: what iris recognition is, why the iris, what the system does end to end.
  2. The pipeline as one visual flow (camera → face landmarks → eye crop → quality gate → segmentation → rubber sheet → iris code → matching → decision), each step with a real picture from this project (a crop, an overlay, a strip, a code) and one or two plain sentences.
  3. The algorithms, each with what it does, why it was chosen over the alternatives, and a picture or chart: Hough circles and the seeded search, Daugman's rubber-sheet model, the log-Gabor filter and 2-bit phase code, masked shifted Hamming distance, the K-frame vote, the eye-region features from S7a.
  4. Results with real charts: CASIA genuine/impostor distance histograms, ROC and EER, rank-1, the open-set simulation, and the webcam results (including what did not work and why: the iris at ~14 px in visible light).
  5. The app: a screenshot of every page, with each section labelled and what it is for (live view, guidance, gate meters, distance chart, result card, registration, users, settings).
  6. The tech stack: Python, OpenCV, NumPy, MediaPipe, FastAPI, the browser front end; what each one does here and why it was picked, as a simple architecture diagram.
  7. Limits and next steps.
- **No faces of the team.** Every picture of a person is a stock photo from the internet with a licence that allows this use (for example Unsplash, Pexels or Wikimedia Commons), downloaded into the repo and credited on the page. The app screenshots are taken with a stock face as the camera source (a demo source that plays a stock photo or clip instead of the webcam), so no real user appears.
- Style: neat and easy to look at, short text, pictures and charts carry the explanation, a plain-language line under every technical term. No walls of text. Every number comes from the project's own results files, not typed in by hand.

**Accept:** a reader with no programming background, given only the page, can say what each pipeline step does and why it is there; every chart is drawn from the real results; the design inspector passes with no FAIL at 1440, 768 and 390.
