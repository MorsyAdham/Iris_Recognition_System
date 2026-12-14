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

**Order (user, 2026-12-13):** S7a, S7 and S8 each need a second person in front of the camera (impostor scores, an unregistered person). They wait until one can be recorded; S10 was done first.

## S12. How it works page as a walk-through presentation (user, 2026-12-14)
**Status (2026-12-14):** the dark cinematic version was rejected; rebuilt as a study guide after the user's reference site, then (user, same day) turned into one scroll story of five pinned scenes with a moving pointer. Waiting for the user to approve the look.
**Goal:** the explainer (`iris/web/explain/`, also on GitHub Pages) feels like a modern presentation: full-screen sections that transform smoothly as you scroll, pinned visuals, and the pipeline shown step by step on one real frame.
- Keep everything data-driven from `data.js` (built by `python -m iris.explain`), working offline from the file, local OFL fonts, credited stock pictures only (no real people, no CASIA images).
- Load `design-taste-frontend` for the page; scroll scenes with a reduced-motion fallback.

**Accept:** the design inspector shows 0 FAIL at 1440, 768 and 390 px, the scene checker passes on desktop, phone and reduced motion, the page opens from the file and from `/explain/`, and `pytest -q` passes.

## S11. Upload mode and more registration shots (user, 2026-12-13)
**Goal:** register and identify people from uploaded images, not only the live camera.
- On the Live page, a switch between **Live** (camera) and **Upload** (static images).
- Upload mode: drop or pick one or more photos of a face, or a video (its frames are sampled, gated and voted on like the live camera; the same `DemoSource`-style reader plays it). Each photo goes through the same pipeline (landmarks, eye crops, gate, every matcher) and shows the same panels as live: eye crops, segmentation, strip, the result card (name and distance, or Not registered).
- Register from uploads: pick several photos or a video of one person, name them, and save them as a user (iris shots per eye plus raw shots, like live registration). Photos that fail the gate are listed with the reason, not silently dropped.
- Settings: the number of shots per eye for registration, above the current fixed 5 (with the minimum of 3 kept), and the number of raw shots.
- The upload size and type limits are shown beside the field. Works without a camera.

- Several people at once (user, 2026-12-13), live and in uploads: each face gets its own box, label and vote. A click on a face chooses the one the panels follow and the one registered. A group photo or video gives one result per person.

**Status (2026-12-13):** built and tested; the file checks pass with the face matcher (see CHANGES.md). Open: the live-camera check of an upload-registered user, and the eye-region matcher's false accept of a stranger at its uncalibrated 0.25.

**Accept:** two people in view are identified at the same time (live and in an uploaded group photo); a person registered from uploaded photos, and one registered from an uploaded video, are each identified from a different uploaded photo, from a different video and from the live camera. An uploaded photo of an unregistered person gives Not registered. The shot count from Settings is used by live and upload registration. Tests cover the upload endpoints without a camera.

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
