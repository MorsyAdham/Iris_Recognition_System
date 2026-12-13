"""Recorded webcam sessions: features per matcher, cross-session evaluation, analysis.

    python -m iris.session --evaluate                 # every session under captures/rec
    python -m iris.session --evaluate --split         # also split each session in two halves
    python -m iris.session --analyze <session folder> # against the enrolled users in db/
    python -m iris.session --enroll <session folder> --name NAME

A session is a folder written by `iris.record` (or the app's Analysis page): NNNN.png
face crops and NNNN.npz landmarks. Its label is the parent folder's name (the person).

Evaluation protocol (per matcher). Every session in turn is enrolled as a one-user
gallery of ENROLL_SHOTS frames spread over the session, and every frame of every
*other* session is scored against it: genuine when the two sessions have the same
label, impostor otherwise. Comparisons are grouped into two folds by the gallery
session (a label's 1st, 3rd, ... session in fold A, its 2nd, 4th, ... in fold B). The
threshold is fitted on one fold (at its equal-error point) and the false-accept and
false-reject rates are reported on the other, then the other way round.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import matchers as M
from .config import CAPTURES_DIR
from .evaluate import equal_error_rate, roc
from .io import read_color

REC_DIR = CAPTURES_DIR / "rec"
ENROLL_SHOTS = 10
CACHE_DIR = "features"      # per-session feature cache (inside the session folder)


@dataclass
class Frame:
    stem: str
    path: Path
    landmarks: np.ndarray
    t: float

    def image(self) -> np.ndarray:
        return read_color(self.path)


def find_sessions(root: Path = REC_DIR) -> list[Path]:
    """Every session folder under root (folders holding NNNN.npz), sorted by label then time."""
    found = {p.parent for p in Path(root).rglob("[0-9][0-9][0-9][0-9].npz") if CACHE_DIR not in p.parts}
    return sorted(found, key=lambda p: (p.parent.name, p.name))


def label_of(folder: Path) -> str:
    return Path(folder).parent.name


def calibrated(root: Path = REC_DIR) -> bool:
    """Thresholds count as calibrated once sessions of at least two different people exist."""
    return len({label_of(f) for f in find_sessions(root)}) >= 2


def load(folder: Path) -> list[Frame]:
    frames = []
    for npz in sorted(Path(folder).glob("[0-9][0-9][0-9][0-9].npz")):
        png = npz.with_suffix(".png")
        if png.exists():
            with np.load(npz) as z:
                frames.append(Frame(npz.stem, png, z["landmarks"].astype(np.float32), float(z["t"])))
    return frames


def extract(folder: Path, matcher: M.Matcher, frames: list[Frame] | None = None,
            cache: bool = True) -> list[dict]:
    """Features of every frame of a session ({} for a frame the matcher cannot use), cached."""
    frames = load(folder) if frames is None else frames
    path = Path(folder) / CACHE_DIR / f"{matcher.name}.pkl"
    stems = [f.stem for f in frames]
    if cache and path.exists():
        with open(path, "rb") as fh:
            data = pickle.load(fh)
        if data.get("stems") == stems and data.get("version") == matcher.version:
            return data["feats"]
    feats = []
    for f in frames:
        try:
            feats.append(matcher.extract(f.image(), f.landmarks))
        except Exception:   # a frame the matcher cannot handle counts as unusable
            feats.append({})
    if cache:
        path.parent.mkdir(exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump({"stems": stems, "version": matcher.version, "feats": feats}, fh)
    return feats


def spread(usable: list[int], n: int) -> list[int]:
    """n indices spread evenly over the usable ones (all of them when there are fewer)."""
    if len(usable) <= n:
        return list(usable)
    return [usable[int(round(k))] for k in np.linspace(0, len(usable) - 1, n)]


def gallery_shots(feats: list[dict], n: int = ENROLL_SHOTS) -> list[int]:
    return spread([i for i, f in enumerate(feats) if f], n)


# ---------------------------------------------------------------- evaluation

@dataclass
class Unit:
    """A session, or half of one with --split."""
    name: str
    label: str
    feats: list[dict]


def rates(genuine: np.ndarray, impostor: np.ndarray, t: float) -> dict:
    return {"far": float((impostor <= t).mean()) if len(impostor) else None,
            "frr": float((genuine > t).mean()) if len(genuine) else None}


def fit_threshold(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Equal-error threshold; when a range of thresholds ties (e.g. separated scores), its middle."""
    t, far, frr = roc(genuine, impostor)
    gap = np.abs(far - frr)
    ties = np.flatnonzero(gap == gap.min())
    lo = t[ties[0]] if np.isfinite(t[ties[0]]) else min(genuine.min(), impostor.min())
    hi = t[ties[-1] + 1] if ties[-1] + 1 < len(t) else t[ties[-1]]
    return float((lo + hi) / 2)


def summary(d: np.ndarray) -> dict:
    if not len(d):
        return {"n": 0}
    return {"n": int(len(d)), "mean": round(float(d.mean()), 4), "std": round(float(d.std()), 4),
            "min": round(float(d.min()), 4), "max": round(float(d.max()), 4)}


def compare(matcher: M.Matcher, units: list[Unit], n_enroll: int = ENROLL_SHOTS) -> list[dict]:
    """Every unit as a one-user gallery against every frame of every other unit."""
    label_count: dict[str, int] = {}
    out = []
    for g in units:
        fold = label_count.get(g.label, 0) % 2
        label_count[g.label] = label_count.get(g.label, 0) + 1
        idx = gallery_shots(g.feats, n_enroll)
        if not idx:
            continue
        gal = M.Gallery(matcher, {g.label: [g.feats[i] for i in idx]})
        for p in units:
            if p is g:
                continue
            for f in p.feats:
                if not f:
                    continue
                fused, _ = gal.scores(f)
                if np.isfinite(fused[0]):
                    out.append({"fold": fold, "genuine": p.label == g.label, "d": float(fused[0]),
                                "gallery": g.name, "probe": p.name})
    return out


def evaluate_matcher(matcher: M.Matcher, units: list[Unit], n_enroll: int = ENROLL_SHOTS) -> dict:
    comps = compare(matcher, units, n_enroll)
    gen = np.array([c["d"] for c in comps if c["genuine"]])
    imp = np.array([c["d"] for c in comps if not c["genuine"]])
    report = {"matcher": matcher.name, "usable_frames": {u.name: f"{sum(bool(f) for f in u.feats)}/{len(u.feats)}"
                                                         for u in units},
              "genuine": summary(gen), "impostor": summary(imp)}
    if len(gen) and len(imp):
        t, far, frr = roc(gen, imp)
        report["eer"], report["eer_threshold"] = equal_error_rate(far, frr, t)
        report["dprime"] = float(abs(imp.mean() - gen.mean()) / np.sqrt((gen.var() + imp.var()) / 2 + 1e-12))
    folds = []
    for fit, test in ((0, 1), (1, 0)):
        fg = np.array([c["d"] for c in comps if c["fold"] == fit and c["genuine"]])
        fi = np.array([c["d"] for c in comps if c["fold"] == fit and not c["genuine"]])
        tg = np.array([c["d"] for c in comps if c["fold"] == test and c["genuine"]])
        ti = np.array([c["d"] for c in comps if c["fold"] == test and not c["genuine"]])
        if not (len(fg) and len(fi) and (len(tg) or len(ti))):
            continue
        thr = fit_threshold(fg, fi)
        folds.append({"fit": "AB"[fit], "test": "AB"[test], "threshold": round(thr, 4),
                      "fit_n": [len(fg), len(fi)], "test_n": [len(tg), len(ti)], **rates(tg, ti, thr)})
    report["folds"] = folds
    report["distances"] = {"genuine": [round(float(x), 4) for x in gen], "impostor": [round(float(x), 4) for x in imp]}
    return report


# ---------------------------------------------------------------- analysis against the database

ANALYSIS_JSON = "analysis.json"
ANALYSIS_DIR = "analysis"     # sample images
SAMPLES = 4                   # frames shown with their processing
IRIS_PER_EYE = 5              # iris templates kept per eye when enrolling from a session


def _jpg(path: Path, img: np.ndarray) -> str:
    from .io import write_image
    write_image(path, img)
    return path.name


def samples(folder: Path, frames: list[Frame], n: int = SAMPLES, names=M.NAMES) -> list[dict]:
    """A few frames with every matcher's processing, saved as JPEGs in <session>/analysis/."""
    import cv2
    from . import periocular
    from .segment import draw_overlay

    out_dir = Path(folder) / ANALYSIS_DIR
    out_dir.mkdir(exist_ok=True)
    iris = M.get("iris")
    out = []
    for i in spread(list(range(len(frames))), n):
        f = frames[i]
        img = f.image()
        item = {"frame": f.stem, "t": round(f.t, 2), "eyes": {}}
        for eye, c in iris.captures(img, f.landmarks).items():
            e = {"crop": _jpg(out_dir / f"{f.stem}_{eye}_crop.jpg", c.crop), "iris_ok": c.good,
                 "failed": list(c.failed)}
            if c.seg is not None:
                e["overlay"] = _jpg(out_dir / f"{f.stem}_{eye}_seg.jpg", draw_overlay(c.gray, c.seg))
            if c.strip is not None:
                e["strip"] = _jpg(out_dir / f"{f.stem}_{eye}_strip.jpg", np.clip(c.strip, 0, 255).astype(np.uint8))
            region, mask = periocular.masked_crop(img, f.landmarks, eye)
            shown = cv2.cvtColor(region, cv2.COLOR_GRAY2BGR)
            shown[mask] = (shown[mask] * 0.5 + np.array([40, 60, 200]) * 0.5).astype(np.uint8)
            e["region"] = _jpg(out_dir / f"{f.stem}_{eye}_region.jpg", shown)
            item["eyes"][eye] = e
        if "face" in names:
            try:
                item["face"] = _jpg(out_dir / f"{f.stem}_face.jpg", M.get("face").aligned(img, f.landmarks))
            except Exception:
                pass
        out.append(item)
    return out


def analyze(folder: Path, db, thresholds: dict[str, float], names=M.NAMES, votes: int = 3,
            progress=None) -> dict:
    """Score every frame of a session against every enrolled user, per matcher; saved as analysis.json."""
    folder = Path(folder)
    frames = load(folder)
    users = {u.id: u.name for u in db.users}
    rep = {"session": f"{label_of(folder)}/{folder.name}", "frames": len(frames),
           "seconds": round(frames[-1].t - frames[0].t, 1) if frames else 0.0,
           "users": users, "calibrated": calibrated(folder.parent.parent), "matchers": {}}
    for step, name in enumerate(names):
        if progress:
            progress(f"{name}: features", step / (len(names) + 1))
        m = M.get(name)
        thr = float(thresholds.get(name, m.default_threshold))
        feats = extract(folder, m, frames)
        gal = db.gallery(m)
        per_user = {uid: [] for uid in gal.users}
        timeline, decisions = [], []
        for f, feat in zip(frames, feats):
            if not feat or not len(gal):
                timeline.append({"t": round(f.t, 2), "user": None, "d": None, "usable": bool(feat)})
                continue
            fused, _ = gal.scores(feat)
            for uid, d in zip(gal.users, fused):
                if np.isfinite(d):
                    per_user[uid].append(round(float(d), 4))
            k = int(np.argmin(fused))
            d = float(fused[k])
            who = gal.users[k] if d <= thr else None
            timeline.append({"t": round(f.t, 2), "user": who, "best": gal.users[k],
                             "d": round(d, 4), "usable": True})
            decisions.append(who)
        # K-frame vote, as in the live app: a decision once the last K usable frames agree
        voted, run = [], []
        for who in decisions:
            run = (run + [who])[-votes:]
            if len(run) == votes and all(r == run[0] for r in run):
                voted.append(who)
        share = {}
        for who in decisions:
            key = who or "unknown"
            share[key] = share.get(key, 0) + 1
        final = max(set(voted), key=voted.count) if voted else None
        rep["matchers"][name] = {
            "threshold": thr, "usable": sum(bool(f) for f in feats), "per_user": per_user,
            "summary": {uid: summary(np.array(v)) for uid, v in per_user.items()},
            "timeline": timeline, "share": share,
            "vote": {"decided": len(voted), "result": "unknown" if voted and final is None else final,
                     "name": users.get(final) if final else ("Not registered" if voted else None)}}
    if progress:
        progress("sample images", len(names) / (len(names) + 1))
    rep["samples"] = samples(folder, frames, names=names)
    (folder / ANALYSIS_JSON).write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return rep


def enroll(folder: Path, db, name: str, n_raw: int = ENROLL_SHOTS, n_iris: int = IRIS_PER_EYE):
    """Enroll a person from a recorded session: raw shots spread over it, plus its best iris templates."""
    import cv2
    frames = load(folder)
    if not frames:
        raise ValueError("the session has no frames")
    idx = spread(list(range(len(frames))), n_raw)
    raw = [(frames[i].image(), frames[i].landmarks) for i in idx]
    feats = extract(folder, M.get("iris"), frames)
    captures = {}
    for eye in ("L", "R"):
        have = [i for i, f in enumerate(feats) if eye in f]
        if len(have) >= 3:
            captures[eye] = [feats[i][eye] for i in spread(have, n_iris)]
    img, lm = raw[len(raw) // 2]
    (x0, y0), (x1, y1) = lm.min(axis=0), lm.max(axis=0)
    side = int(max(x1 - x0, y1 - y0))
    cx, cy = int((x0 + x1) / 2), int((y0 + y1) / 2)
    h, w = img.shape[:2]
    crop = img[max(0, cy - side // 2):min(h, cy + side // 2), max(0, cx - side // 2):min(w, cx + side // 2)]
    thumb = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_AREA)
    return db.enroll(name, captures, thumb, raw)


def build_units(folders: list[Path], matcher: M.Matcher, split: bool = False) -> list[Unit]:
    units = []
    for folder in folders:
        feats = extract(folder, matcher)
        name = f"{label_of(folder)}/{folder.name}"
        if split:
            h = len(feats) // 2
            units += [Unit(name + "a", label_of(folder), feats[:h]), Unit(name + "b", label_of(folder), feats[h:])]
        else:
            units.append(Unit(name, label_of(folder), feats))
    return units


def evaluate(folders: list[Path], names=M.NAMES, split: bool = False, n_enroll: int = ENROLL_SHOTS) -> dict:
    out = {"sessions": [f"{label_of(f)}/{f.name}" for f in folders], "split": split,
           "enroll_shots": n_enroll, "matchers": {}}
    for name in names:
        t0 = time.perf_counter()
        m = M.get(name)
        out["matchers"][name] = evaluate_matcher(m, build_units(folders, m, split), n_enroll)
        out["matchers"][name]["seconds"] = round(time.perf_counter() - t0, 1)
    return out


def print_report(rep: dict) -> None:
    print(f"sessions: {', '.join(rep['sessions'])}{'  (each split in halves)' if rep['split'] else ''}")
    for name, r in rep["matchers"].items():
        g, i = r["genuine"], r["impostor"]
        print(f"\n[{name}] usable frames: {r['usable_frames']}  ({r['seconds']} s)")
        print(f"  genuine  {g}")
        print(f"  impostor {i}")
        if "eer" in r:
            print(f"  EER {r['eer']:.1%} at {r['eer_threshold']:.4f}, d' {r['dprime']:.2f}")
        for f in r["folds"]:
            far = "-" if f["far"] is None else f"{f['far']:.1%}"
            frr = "-" if f["frr"] is None else f"{f['frr']:.1%}"
            print(f"  fit {f['fit']} -> test {f['test']}: threshold {f['threshold']:.4f}, "
                  f"FAR {far} (n={f['test_n'][1]}), FRR {frr} (n={f['test_n'][0]})")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--split", action="store_true", help="split each session into two halves")
    ap.add_argument("--matchers", default=",".join(M.NAMES))
    ap.add_argument("--root", type=Path, default=REC_DIR)
    ap.add_argument("--out", type=Path, default=None, help="write the report as JSON here")
    ap.add_argument("--analyze", type=Path, default=None, metavar="SESSION")
    ap.add_argument("--enroll", type=Path, default=None, metavar="SESSION")
    ap.add_argument("--name", default=None, help="name for --enroll (default: the session's label)")
    args = ap.parse_args(argv)
    if args.analyze or args.enroll:
        from .database import Database
        db = Database()
        if args.enroll:
            u = enroll(args.enroll, db, args.name or label_of(args.enroll))
            print(f"enrolled {u.name} ({u.id}): iris eyes {u.eyes}, {u.raw} raw shots")
        if args.analyze:
            rep = analyze(args.analyze, db, {})
            for name, r in rep["matchers"].items():
                print(f"[{name}] usable {r['usable']}/{rep['frames']}, share {r['share']}, vote {r['vote']}")
    if args.evaluate:
        folders = find_sessions(args.root)
        if not folders:
            raise SystemExit(f"no sessions under {args.root} (record one with python -m iris.record)")
        rep = evaluate(folders, args.matchers.split(","), args.split)
        print_report(rep)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
            print(f"\nreport: {args.out}")


if __name__ == "__main__":
    main()
