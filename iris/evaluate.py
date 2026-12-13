"""Verification and identification metrics for a set of templates.

    python -m iris.evaluate --features legacy

Genuine pairs share an identity (subject + eye); impostor pairs are all other
pairs, randomly sampled when there are more than --max-impostors. Writes
metrics.json, a score histogram and a ROC curve to results/eval/<run-name>/.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .config import RESULTS_DIR
from .match import euclidean_distance, hamming_packed, pack_code

EVAL_DIR = RESULTS_DIR / "eval"
FEATURE_SETS = ("iriscode", "legacy")
MAX_SHIFT = 8  # code columns (of 256), about +-11 degrees

# pair_distance(idx_a, idx_b) -> distances, for two equal-length index arrays.
PairDistance = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class TemplateSet:
    identities: list[str]
    pair_distance: PairDistance
    description: str = ""


# ---------------------------------------------------------------- pairs

def genuine_pairs(identities) -> np.ndarray:
    ids = np.asarray(identities)
    pairs = []
    for ident in np.unique(ids):
        idx = np.flatnonzero(ids == ident)
        a, b = np.triu_indices(len(idx), k=1)
        pairs.append(np.stack([idx[a], idx[b]], axis=1))
    return np.concatenate(pairs) if pairs else np.empty((0, 2), int)


def impostor_pairs(identities, max_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """All different-identity pairs (i < j), or a random sample of max_pairs of them."""
    ids = np.asarray(identities)
    _, codes = np.unique(ids, return_inverse=True)
    n = len(ids)
    counts = np.bincount(codes)
    total = (n * (n - 1) - np.sum(counts * (counts - 1))) // 2
    if total <= max_pairs:
        a, b = np.triu_indices(n, k=1)
        keep = codes[a] != codes[b]
        return np.stack([a[keep], b[keep]], axis=1)
    found: set[tuple[int, int]] = set()
    while len(found) < max_pairs:
        a = rng.integers(0, n, size=2 * max_pairs)
        b = rng.integers(0, n, size=2 * max_pairs)
        keep = codes[a] != codes[b]
        for i, j in zip(np.minimum(a, b)[keep], np.maximum(a, b)[keep]):
            found.add((int(i), int(j)))
            if len(found) == max_pairs:
                break
    return np.array(sorted(found))


def batched(pair_distance: PairDistance, pairs: np.ndarray, batch: int = 20_000) -> np.ndarray:
    out = [pair_distance(pairs[k:k + batch, 0], pairs[k:k + batch, 1]) for k in range(0, len(pairs), batch)]
    return np.concatenate(out) if out else np.empty(0)


# ---------------------------------------------------------------- metrics

def roc(genuine: np.ndarray, impostor: np.ndarray):
    """FAR and FRR at every candidate threshold (accept when distance <= t)."""
    thresholds = np.unique(np.concatenate([genuine, impostor]))
    g = np.sort(genuine)
    i = np.sort(impostor)
    far = np.searchsorted(i, thresholds, side="right") / len(i)
    frr = 1.0 - np.searchsorted(g, thresholds, side="right") / len(g)
    # Threshold below every score: nothing accepted.
    thresholds = np.concatenate([[-np.inf], thresholds])
    far = np.concatenate([[0.0], far])
    frr = np.concatenate([[1.0], frr])
    return thresholds, far, frr


def equal_error_rate(far, frr, thresholds) -> tuple[float, float]:
    k = int(np.argmin(np.abs(far - frr)))
    return float((far[k] + frr[k]) / 2), float(thresholds[k])


def frr_at_far(far, frr, target: float) -> float:
    ok = far <= target
    return float(np.min(frr[ok]))


def d_prime(genuine, impostor) -> float:
    return float(abs(np.mean(impostor) - np.mean(genuine))
                 / np.sqrt((np.var(genuine) + np.var(impostor)) / 2))


def rank1_accuracy(templates: TemplateSet) -> tuple[float, int, int]:
    """First image of each identity is the gallery, the rest are probes."""
    ids = np.asarray(templates.identities)
    _, first = np.unique(ids, return_index=True)
    gallery = np.sort(first)
    probes = np.setdiff1d(np.arange(len(ids)), gallery)
    correct = 0
    chunk = max(1, 20_000 // len(gallery))
    for k in range(0, len(probes), chunk):
        p = probes[k:k + chunk]
        pa = np.repeat(p, len(gallery))
        ga = np.tile(gallery, len(p))
        dist = templates.pair_distance(pa, ga).reshape(len(p), len(gallery))
        best = gallery[np.argmin(dist, axis=1)]
        correct += int(np.sum(ids[best] == ids[p]))
    return correct / len(probes), len(gallery), len(probes)


def evaluate(templates: TemplateSet, max_impostors: int = 1_000_000, seed: int = 0) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    gp = genuine_pairs(templates.identities)
    ip = impostor_pairs(templates.identities, max_impostors, rng)
    genuine = batched(templates.pair_distance, gp)
    impostor = batched(templates.pair_distance, ip)
    thresholds, far, frr = roc(genuine, impostor)
    eer, eer_threshold = equal_error_rate(far, frr, thresholds)
    rank1, n_gallery, n_probes = rank1_accuracy(templates)
    metrics = {
        "description": templates.description,
        "templates": len(templates.identities),
        "identities": len(set(templates.identities)),
        "genuine_pairs": len(genuine),
        "impostor_pairs": len(impostor),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "frr_at_far_0.1%": frr_at_far(far, frr, 0.001),
        "frr_at_far_1%": frr_at_far(far, frr, 0.01),
        "d_prime": d_prime(genuine, impostor),
        "genuine_mean": float(np.mean(genuine)),
        "impostor_mean": float(np.mean(impostor)),
        "rank1": rank1,
        "rank1_gallery": n_gallery,
        "rank1_probes": n_probes,
        "seed": seed,
    }
    curves = {"genuine": genuine, "impostor": impostor, "far": far, "frr": frr}
    return metrics, curves


# ---------------------------------------------------------------- output

def curve_summary(genuine: np.ndarray, impostor: np.ndarray, step: float = 0.01) -> dict:
    """Small JSON form of the score distributions and the ROC, for charts drawn elsewhere.

    Histogram: counts per bin of width `step` from 0 to the largest score. ROC: FAR and
    FRR at thresholds every step/2 (accept when distance <= t)."""
    top = float(np.ceil(max(genuine.max(), impostor.max()) / step) * step)
    edges = np.round(np.arange(0.0, top + step / 2, step), 6)
    ts = np.round(np.arange(0.0, top + step / 4, step / 2), 6)
    g, i = np.sort(genuine), np.sort(impostor)
    return {
        "bin_edges": edges.tolist(),
        "genuine_counts": np.histogram(genuine, edges)[0].tolist(),
        "impostor_counts": np.histogram(impostor, edges)[0].tolist(),
        "thresholds": ts.tolist(),
        "far": (np.searchsorted(i, ts, side="right") / len(i)).round(7).tolist(),
        "frr": (1 - np.searchsorted(g, ts, side="right") / len(g)).round(7).tolist(),
    }


def save_run(out_dir: Path, metrics: dict, curves: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "curves.json").write_text(json.dumps(curve_summary(curves["genuine"], curves["impostor"])),
                                         encoding="utf-8")

    g, i = curves["genuine"], curves["impostor"]
    bins = np.linspace(min(g.min(), i.min()), max(g.max(), i.max()), 80)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(i, bins=bins, density=True, alpha=0.6, label=f"impostor (n={len(i)})")
    ax.hist(g, bins=bins, density=True, alpha=0.6, label=f"genuine (n={len(g)})")
    ax.axvline(metrics["eer_threshold"], color="k", ls="--", lw=1, label="EER threshold")
    ax.set_xlabel("distance")
    ax.set_ylabel("density")
    ax.set_title(f"{metrics['description']}  EER={metrics['eer']:.2%}  d'={metrics['d_prime']:.2f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "histogram.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    far = np.clip(curves["far"], 1e-6, 1)
    ax.semilogx(far, 1 - curves["frr"])
    ax.set_xlabel("false accept rate")
    ax.set_ylabel("genuine accept rate")
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title("ROC")
    fig.tight_layout()
    fig.savefig(out_dir / "roc.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------- feature sets

def load_legacy(features_dir: Path = RESULTS_DIR / "features") -> TemplateSet:
    """Legacy 8-dim Gabor mean/std vectors, z-scored per dimension, Euclidean distance."""
    paths = sorted(p for p in features_dir.rglob("*.npy") if p.parent.name in ("L", "R"))
    if not paths:
        raise SystemExit(f"No legacy features in {features_dir}. They come from the original prototype "
                         "(git tag `prototype`, feature_extraction/feature_extraction.py).")
    x = np.stack([np.load(p).astype(float).ravel() for p in paths])
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-12)
    identities = [p.parent.parent.name + p.parent.name for p in paths]
    return TemplateSet(identities, lambda a, b: euclidean_distance(x[a], x[b]),
                       "legacy 8-dim Gabor, z-scored Euclidean")


def iriscode_set(identities, codes, max_shift: int = MAX_SHIFT, description: str = "") -> TemplateSet:
    """TemplateSet over Template objects: masked Hamming distance, best of +-max_shift columns."""
    c = np.stack([pack_code(t.code) for t in codes])
    m = np.stack([pack_code(t.mask) for t in codes])
    return TemplateSet(list(identities), lambda a, b: hamming_packed(c[a], m[a], c[b], m[b], max_shift)[0],
                       description or f"iris code, masked Hamming, shift +-{max_shift}")


def load_iriscode(template_dir: Path = RESULTS_DIR / "templates", max_shift: int = MAX_SHIFT) -> TemplateSet:
    """Templates written by python -m iris.pipeline."""
    from .encode import Template

    paths = sorted(p for p in template_dir.rglob("*.npz") if p.parent.name in ("L", "R"))
    if not paths:
        raise SystemExit(f"No templates in {template_dir}. Run python -m iris.pipeline first.")
    identities = [p.parent.parent.name + p.parent.name for p in paths]
    return iriscode_set(identities, [Template.load(p) for p in paths], max_shift)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", choices=FEATURE_SETS, required=True)
    parser.add_argument("--run-name", help="output folder under results/eval (default: the feature set name)")
    parser.add_argument("--max-impostors", type=int, default=1_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-shift", type=int, default=MAX_SHIFT, help="iris code: columns to try either way")
    args = parser.parse_args(argv)

    templates = load_iriscode(max_shift=args.max_shift) if args.features == "iriscode" else load_legacy()
    metrics, curves = evaluate(templates, args.max_impostors, args.seed)
    out_dir = EVAL_DIR / (args.run_name or args.features)
    save_run(out_dir, metrics, curves)
    for key in ("templates", "identities", "genuine_pairs", "impostor_pairs", "eer",
                "frr_at_far_0.1%", "frr_at_far_1%", "d_prime", "rank1"):
        print(f"{key:>16}: {metrics[key]:.4f}" if isinstance(metrics[key], float) else f"{key:>16}: {metrics[key]}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
