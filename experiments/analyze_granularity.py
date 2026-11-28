"""
RQ4: taxonomy granularity sensitivity over identical matched project-level folds.

Evaluates whether refining the nested taxonomy from |T| = 8 to |T| = 16 and
|T| = 32 recovers cross-project detection performance, both for:
  1. `op|ggnn`      : the operation taxonomy alone (phi_16 / phi_32 vs phi_8)
  2. `op_kind|ggnn` : the combined representation (kappa + phi_16 / phi_32 vs kappa + phi_8)

Verifies that fold assignments (held-out project sets) match across runs before
computing paired differences and 95% project-cluster bootstrap CIs.
"""

import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from utils.protocol import (
    cluster_bootstrap_ci, fast_roc_auc, fast_average_precision,
)

RESULTS = Path(__file__).parent / "results"
RUNS = [(8, "core_bigvul"), (16, "taxonomy_t16"), (32, "taxonomy_t32")]
CELLS = [("op|ggnn", "Operation only ($\\phi_{|\\mathcal{T}|}$)"),
         ("op_kind|ggnn", "Operation $+$ kind ($\\kappa + \\phi_{|\\mathcal{T}|}$)")]


def _auc(y, s):
    return fast_roc_auc(np.asarray(y), np.asarray(s))


def _ap(y, s):
    return fast_average_precision(np.asarray(y), np.asarray(s))


def load_file(stem):
    p = RESULTS / f"{stem}.json"
    return json.load(open(p)) if p.exists() else None


def pooled(cell_a, cell_b, folds, metric_fn, n_boot, n_seeds=10):
    ys, sa, sb, gs = [], [], [], []
    for f in folds:
        fa, fb = cell_a["scores"].get(f), cell_b["scores"].get(f)
        if not fa or not fb:
            continue
        ys += fa["y"]
        sa += fa["s"]
        sb += fb["s"]
        gs += [f"{f}:{g}" for g in fa["groups"]]
    if not ys:
        return None
    out, excl = None, []
    for s in range(n_seeds):
        c = cluster_bootstrap_ci(ys, sa, sb, gs, metric_fn,
                                 n_boot=n_boot, seed=s)
        if s == 0:
            out = c
        excl.append(1.0 if (c["lo"] > 0 or c["hi"] < 0) else 0.0)
    out["seed_stability"] = float(np.mean(excl))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--output", default=str(RESULTS / "granularity_analysis.json"))
    args = ap.parse_args()

    raw = {t: load_file(stem) for t, stem in RUNS}
    have_t = sorted(t for t, d in raw.items() if d is not None)
    print("granularities with data:", have_t)
    if not have_t:
        return

    base_t = min(have_t)
    out = {"reference": base_t, "comparisons": {}, "by_mode": {}, "fold_check": {}}

    for cell_key, label in CELLS:
        mode_name = cell_key.split("|")[0]
        base = raw[base_t].get(cell_key)
        if not base:
            continue
        out["by_mode"][mode_name] = {}

        for t in have_t:
            if t == base_t:
                continue
            cell = raw[t].get(cell_key)
            if not cell:
                continue
            common = sorted(set(cell.get("scores", {})) & set(base.get("scores", {})),
                            key=int)
            mismatched = [
                f for f in common
                if set(cell["scores"][f]["groups"]) != set(base["scores"][f]["groups"])
            ]
            out["fold_check"][f"{mode_name}_{t}_vs_{base_t}"] = {
                "common_folds": common,
                "mismatched_folds": mismatched,
            }
            if mismatched or not common:
                print(f"  {cell_key} |T|={t}: mismatched or empty folds; skipping")
                continue

            entry = {"n_folds": len(common), "folds": common, "label": label}
            for metric, fn in (("auc", _auc), ("auprc", _ap)):
                a = np.array([cell[metric][cell["folds"].index(int(f))] for f in common])
                b = np.array([base[metric][base["folds"].index(int(f))] for f in common])
                ci = pooled(cell, base, common, fn, args.n_boot)
                crosses = not (ci["lo"] > 0 or ci["hi"] < 0)
                entry[metric] = {
                    "per_fold_mean": float((a - b).mean()),
                    "wins": int((a - b > 0).sum()),
                    **ci,
                    "verdict": ("INCONCLUSIVE (CI crosses 0)" if crosses
                                else ("finer HELPS" if ci["diff"] > 0 else "finer HURTS")),
                    f"mean_{metric}_fine": float(a.mean()),
                    f"mean_{metric}_coarse": float(b.mean()),
                }
                print(f"  {mode_name:<8} |T|={t} vs |T|={base_t} [{metric.upper()}] "
                      f"n={len(common)} folds  "
                      f"fine={a.mean():.4f} vs coarse={b.mean():.4f}  "
                      f"d={ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}] "
                      f"p={ci['p_two_sided']:.3f}  {entry[metric]['verdict']}")
            out["by_mode"][mode_name][str(t)] = entry
            if mode_name == "op_kind":
                out["comparisons"][str(t)] = entry

    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
