"""Enrollment database and 1:N identification.

    python -m iris.database --simulate     # CASIA open-set simulation (needs python -m iris.pipeline first)

Layout of the store (default db/, gitignored):

    users.json                      users: id, name, created, template counts per eye
    users/<id>/<L|R>_<n>.npz        iris templates (encode.Template)
    users/<id>/thumb.png            optional thumbnail
    users/<id>/raw/<n>.png|.npz     raw shots: face crop + 478 landmarks, so every matcher
                                    (iris, eye region, face; see iris.matchers) can be
                                    recomputed from them

Identification compares a probe (one template per eye, L and/or R) with every
enrolled template of the same eye. A user's score for an eye is the best
(lowest) Hamming distance over their templates; when the probe and the user
share both eyes, the two eye scores are averaged. The user with the lowest
score wins, and the result is "unknown" when that score is above the threshold.
"""
from __future__ import annotations

import argparse
import json
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import DB_DIR
from .encode import Template
from .io import read_color, write_image
from .match import hamming_packed, pack_code

EYES = ("L", "R")
MIN_CAPTURES = 3            # good captures needed per enrolled eye
MIN_VALID_FRACTION = 0.25   # a capture is good when at least this fraction of its bits is valid
MAX_SHIFT = 8               # code columns tried either way (same as iris.evaluate)
MIN_RAW = 3                 # raw shots needed to enroll without iris templates
# Accept when the fused distance is <= this. Set before the first simulation
# run. On the enrolled half of the CASIA simulation (probe's own user removed)
# the 0.1% / 1% open-set false-accept points sit at 0.413 / 0.422: ten times the
# false accepts over 0.009 of distance, so 0.40 keeps a margin just below the
# 0.1% point. Not tuned on the unenrolled half the false-accept rate is
# reported on. Webcam captures get their own value in S8.
DEFAULT_THRESHOLD = 0.40


@dataclass
class User:
    id: str
    name: str
    created: str
    eyes: dict[str, int] = field(default_factory=dict)  # eye -> number of templates
    raw: int = 0                                         # raw shots (face crop + landmarks)


@dataclass
class Identification:
    user: User | None                      # None = unknown (or empty database)
    distance: float                        # best fused distance, also reported when unknown
    eyes: dict[str, float]                 # per-eye distance of the best candidate
    candidate: User | None = None          # best candidate even when it is above the threshold


def is_good(t: Template) -> bool:
    return float(t.mask.mean()) >= MIN_VALID_FRACTION


class Database:
    def __init__(self, root: Path | str = DB_DIR, threshold: float = DEFAULT_THRESHOLD):
        self.root = Path(root)
        self.threshold = threshold
        self.users: list[User] = []
        self._load()

    # ------------------------------------------------------------ storage

    @property
    def _index(self) -> Path:
        return self.root / "users.json"

    def _user_dir(self, user_id: str) -> Path:
        return self.root / "users" / user_id

    def _load(self) -> None:
        if self._index.exists():
            data = json.loads(self._index.read_text(encoding="utf-8"))
            self.users = [User(**u) for u in data["users"]]
        self._build_gallery()

    def _save_index(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._index.with_suffix(".tmp")
        payload = {"users": [vars(u) for u in self.users]}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self._index)

    def _build_gallery(self) -> None:
        """Pack every enrolled template once: per eye, codes/masks (n, cols, words) and the owner's index."""
        self._gallery: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for eye in EYES:
            codes, masks, owners = [], [], []
            for ui, u in enumerate(self.users):
                for k in range(u.eyes.get(eye, 0)):
                    t = Template.load(self._user_dir(u.id) / f"{eye}_{k}.npz")
                    codes.append(pack_code(t.code))
                    masks.append(pack_code(t.mask))
                    owners.append(ui)
            if codes:
                self._gallery[eye] = (np.stack(codes), np.stack(masks), np.array(owners))
        self._galleries: dict = {}   # matcher name -> iris.matchers.Gallery, built on first use

    def gallery(self, matcher):
        """Enrolled features of a matcher (iris.matchers.Matcher), over every user that has some.

        Iris uses the stored templates; the other matchers are computed from the raw shots."""
        if matcher.name not in self._galleries:
            from .matchers import Gallery
            feats = {}
            for u in self.users:
                if matcher.name == "iris":
                    shots = [{eye: Template.load(self._user_dir(u.id) / f"{eye}_{k}.npz")}
                             for eye in EYES for k in range(u.eyes.get(eye, 0))]
                else:
                    shots = [f for f in (matcher.extract(img, lm) for img, lm in self.raw_shots(u.id)) if f]
                if shots:
                    feats[u.id] = shots
            self._galleries[matcher.name] = Gallery(matcher, feats)
        return self._galleries[matcher.name]

    def identify_with(self, matcher, probe: dict, threshold: float) -> Identification:
        """identify() for any matcher: probe is matcher.extract() output."""
        gal = self.gallery(matcher)
        fused, per_part = gal.scores(probe)
        if len(fused) == 0 or not np.isfinite(fused).any():
            return Identification(None, 1.0, {})
        k = int(np.argmin(fused))
        best = self.get(gal.users[k])
        dist = float(fused[k])
        parts = {p: float(d[k]) for p, d in per_part.items() if not np.isnan(d[k])}
        return Identification(best if dist <= threshold else None, dist, parts, best)

    # ------------------------------------------------------------ users

    def enroll(self, name: str, captures: dict[str, list[Template]], thumbnail: np.ndarray | None = None,
               raw: list[tuple[np.ndarray, np.ndarray]] | None = None) -> User:
        """Store a new user.

        Each supplied eye needs >= MIN_CAPTURES good iris captures. raw holds (face crop,
        landmarks) shots for the other matchers. A user needs one enrolled eye, or at
        least MIN_RAW raw shots (an eye that falls short is then dropped, not an error)."""
        name = name.strip()
        if not name:
            raise ValueError("name is empty")
        raw = list(raw or [])
        good = {eye: [t for t in captures.get(eye, []) if is_good(t)] for eye in EYES}
        for eye in EYES:
            if captures.get(eye) and len(good[eye]) < MIN_CAPTURES:
                if len(raw) >= MIN_RAW:
                    good[eye] = []
                else:
                    raise ValueError(f"eye {eye}: {len(good[eye])} good captures, need {MIN_CAPTURES}")
        if not any(good.values()) and len(raw) < MIN_RAW:
            raise ValueError(f"no eye has {MIN_CAPTURES} good captures and fewer than {MIN_RAW} raw shots")
        user = User(uuid.uuid4().hex[:12], name, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    {eye: len(ts) for eye, ts in good.items() if ts}, len(raw))
        folder = self._user_dir(user.id)
        folder.mkdir(parents=True, exist_ok=True)
        for eye, ts in good.items():
            for k, t in enumerate(ts):
                t.save(folder / f"{eye}_{k}.npz")
        for k, (img, lm) in enumerate(raw):
            write_image(folder / "raw" / f"{k:04d}.png", img)
            np.savez_compressed(folder / "raw" / f"{k:04d}.npz", landmarks=np.asarray(lm, np.float32))
        if thumbnail is not None:
            folder.mkdir(parents=True, exist_ok=True)
            write_image(folder / "thumb.png", thumbnail)
        self.users.append(user)
        self._save_index()
        self._build_gallery()
        return user

    def delete(self, user_id: str) -> bool:
        before = len(self.users)
        self.users = [u for u in self.users if u.id != user_id]
        if len(self.users) == before:
            return False
        shutil.rmtree(self._user_dir(user_id), ignore_errors=True)
        self._save_index()
        self._build_gallery()
        return True

    def get(self, user_id: str) -> User | None:
        return next((u for u in self.users if u.id == user_id), None)

    def raw_shots(self, user_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
        """The user's raw shots as (face crop, landmarks); [] for users enrolled before S7a."""
        out = []
        for npz in sorted((self._user_dir(user_id) / "raw").glob("*.npz")):
            with np.load(npz) as z:
                out.append((read_color(npz.with_suffix(".png")), z["landmarks"]))
        return out

    def thumbnail(self, user_id: str) -> np.ndarray | None:
        path = self._user_dir(user_id) / "thumb.png"
        return read_color(path) if path.exists() else None

    # ------------------------------------------------------------ matching

    def scores(self, probe: dict[str, Template]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Per-user fused distance (inf when no eye in common) and per-eye distance (nan when missing)."""
        n = len(self.users)
        per_eye: dict[str, np.ndarray] = {}
        for eye, t in probe.items():
            if t is None or eye not in self._gallery:
                continue
            codes, masks, owners = self._gallery[eye]
            pc = np.broadcast_to(pack_code(t.code), codes.shape)
            pm = np.broadcast_to(pack_code(t.mask), masks.shape)
            d, _ = hamming_packed(pc, pm, codes, masks, MAX_SHIFT)
            best = np.full(n, np.inf)
            np.minimum.at(best, owners, d)
            per_eye[eye] = np.where(np.isinf(best), np.nan, best)
        if not per_eye:
            return np.full(n, np.inf), per_eye
        stack = np.stack(list(per_eye.values()))
        have = ~np.isnan(stack)
        count = have.sum(axis=0)
        fused = np.where(count > 0, np.where(have, stack, 0).sum(axis=0) / np.maximum(count, 1), np.inf)
        return fused, per_eye

    def identify(self, probe: dict[str, Template], threshold: float | None = None) -> Identification:
        """Best match over all enrolled users; user is None when the distance is above the threshold."""
        threshold = self.threshold if threshold is None else threshold
        fused, per_eye = self.scores(probe)
        if len(fused) == 0 or not np.isfinite(fused).any():
            return Identification(None, 1.0, {})
        k = int(np.argmin(fused))
        eyes = {eye: float(d[k]) for eye, d in per_eye.items() if not np.isnan(d[k])}
        best = self.users[k]
        dist = float(fused[k])
        return Identification(best if dist <= threshold else None, dist, eyes, best)


# ---------------------------------------------------------------- CASIA simulation

def simulate(seed: int = 0, target_far: float = 0.01) -> dict:
    """Enroll half the CASIA subjects (first 3 good images per eye), probe with the rest.

    Probes from enrolled subjects measure rank-1 and correct identification;
    probes from the other half measure the open-set false-accept rate. Single
    eye probes use one image; fused probes pair the i-th left with the i-th
    right probe image of a subject.
    """
    import csv
    import tempfile

    from .config import RESULTS_DIR

    tdir = RESULTS_DIR / "templates"
    if not (tdir / "index.csv").exists():
        raise SystemExit(f"No templates in {tdir}. Run python -m iris.pipeline first.")
    by_eye: dict[tuple[str, str], list[Template]] = {}
    with open(tdir / "index.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["ok"] != "1":
                continue
            p = Path(row["path"])
            t = Template.load(tdir / p)
            if is_good(t):
                by_eye.setdefault((p.parts[0], p.parts[1]), []).append(t)
    subjects = sorted({s for s, _ in by_eye})
    rng = np.random.default_rng(seed)
    enrolled_subjects = set(rng.permutation(subjects)[: len(subjects) // 2])

    with tempfile.TemporaryDirectory() as tmp:
        db = Database(tmp)
        # probes: (true subject or None, {eye: Template}, kind)
        probes: list[tuple[str | None, dict[str, Template], str]] = []
        excluded_eyes = 0
        for s in subjects:
            eye_probes = {}
            if s in enrolled_subjects:
                caps = {}
                for eye in EYES:
                    ts = by_eye.get((s, eye), [])
                    if not ts:
                        continue
                    if len(ts) < MIN_CAPTURES + 1:
                        excluded_eyes += 1
                        continue
                    caps[eye] = ts[:MIN_CAPTURES]
                    eye_probes[eye] = ts[MIN_CAPTURES:]
                if not caps:
                    continue
                db.enroll(s, caps)
                truth = s
            else:
                eye_probes = {eye: by_eye[(s, eye)] for eye in EYES if (s, eye) in by_eye}
                truth = None
            for eye, ts in eye_probes.items():
                probes += [(truth, {eye: t}, "single") for t in ts]
            if len(eye_probes) == 2:
                probes += [(truth, {"L": a, "R": b}, "fused") for a, b in zip(eye_probes["L"], eye_probes["R"])]

        names = np.array([u.name for u in db.users])
        rows = []
        for truth, probe, kind in probes:
            fused, _ = db.scores(probe)
            k = int(np.argmin(fused))
            own = np.flatnonzero(names == truth)
            other = fused.copy()
            other[own] = np.inf  # best impostor score: the probe's own user removed
            rows.append((truth, kind, names[k], fused[k], other.min()))

    def report(threshold: float, kind: str) -> dict:
        known = [r for r in rows if r[1] == kind and r[0] is not None]
        unknown = [r for r in rows if r[1] == kind and r[0] is None]
        correct = sum(r[2] == r[0] and r[3] <= threshold for r in known)
        wrong = sum(r[2] != r[0] and r[3] <= threshold for r in known)
        return {
            "known_probes": len(known),
            "unknown_probes": len(unknown),
            "rank1": sum(r[2] == r[0] for r in known) / len(known),
            "correct_identify": correct / len(known),
            "false_reject": sum(r[3] > threshold for r in known) / len(known),
            "misidentify": wrong / len(known),
            "false_accept": sum(r[3] <= threshold for r in unknown) / len(unknown),
        }

    # calibration on the enrolled half only: impostor scores with the own user removed
    impostor = np.array([r[4] for r in rows if r[1] == "single" and r[0] is not None])
    calibrated = float(np.quantile(impostor, target_far))
    thresholds = sorted({DEFAULT_THRESHOLD, round(calibrated, 3), 0.36, 0.38, 0.42, 0.44, 0.45})
    return {
        "seed": seed,
        "subjects": len(subjects),
        "enrolled_users": len(db.users),
        "gallery_templates": sum(sum(u.eyes.values()) for u in db.users),
        "excluded_eyes_lt4_images": excluded_eyes,
        "calibrated_threshold": calibrated,
        "default_threshold": DEFAULT_THRESHOLD,
        "results": {f"{t:.3f}": {kind: report(t, kind) for kind in ("single", "fused")} for t in thresholds},
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--simulate", action="store_true", help="run the CASIA open-set simulation")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if not args.simulate:
        db = Database()
        print(f"{len(db.users)} users in {db.root}")
        for u in db.users:
            print(f"  {u.id}  {u.name}  {u.eyes}  {u.created}")
        return
    from .config import RESULTS_DIR

    res = simulate(args.seed)
    out = RESULTS_DIR / "eval" / "identify_sim.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"subjects {res['subjects']}, enrolled users {res['enrolled_users']}, "
          f"gallery templates {res['gallery_templates']}, eyes excluded (<4 images) {res['excluded_eyes_lt4_images']}")
    print(f"calibrated threshold (1% open-set FAR on the enrolled half): {res['calibrated_threshold']:.4f}")
    print(f"{'thr':>6} {'kind':>6} {'known':>6} {'unk':>6} {'rank1':>7} {'ident':>7} {'FRR':>7} {'misID':>7} {'FAR':>7}")
    for t, by_kind in res["results"].items():
        for kind, r in by_kind.items():
            mark = " *" if float(t) == DEFAULT_THRESHOLD else ""
            print(f"{t:>6} {kind:>6} {r['known_probes']:>6} {r['unknown_probes']:>6} {r['rank1']:>7.2%} "
                  f"{r['correct_identify']:>7.2%} {r['false_reject']:>7.2%} {r['misidentify']:>7.2%} "
                  f"{r['false_accept']:>7.2%}{mark}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
