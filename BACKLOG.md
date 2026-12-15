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
**2026-12-14:** a session of a second person had been recorded, so S7a was done ahead of S11 (the user left the choice to the assistant): its calibration was what S11's "Not registered" check was waiting for.
**2026-12-15:** S7 closed with that second person's recorded session as the unregistered person.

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
