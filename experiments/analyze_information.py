"""
Exact information-theoretic redundancy analysis between the engineered
operation taxonomy phi and the grammar-kind alphabet kappa.

Computes over deduplicated AST corpora:
  H(phi | kind)   conditional entropy of the operation label given grammar kind
  H(kind | phi)   conditional entropy of grammar kind given the operation label
  I(phi ; kind)   mutual information
  determinism     fraction of nodes whose phi label equals the majority label
                  for their grammar kind

Uses vectorised per-function joint count matrices so 2,000-resample function
bootstrap confidence intervals run in seconds across full corpora.
"""

import argparse
import collections
import glob
import json
import math
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch

from data.loaders.ast_graphs import NUM_AST_KINDS
from data.loaders.real_datasets import dedupe_functions
from data.morphology import get_taxonomy


def _entropies_from_joint(joint_2d: np.ndarray):
    """
    Given joint counts of shape (B, P, K), return (H_phi, H_kind, H_phi_given_k, H_k_given_phi)
    each of shape (B,).
    """
    totals = joint_2d.sum(axis=(1, 2), keepdims=True)  # (B, 1, 1)
    p_jk = joint_2d / np.maximum(totals, 1.0)          # (B, P, K)
    p_p = p_jk.sum(axis=2)                             # (B, P)
    p_k = p_jk.sum(axis=1)                             # (B, K)

    def _h(prob_2d):
        with np.errstate(divide="ignore", invalid="ignore"):
            lp = np.where(prob_2d > 0, np.log2(prob_2d), 0.0)
        return -(prob_2d * lp).sum(axis=1)

    h_phi = _h(p_p)
    h_kind = _h(p_k)
    with np.errstate(divide="ignore", invalid="ignore"):
        lp_jk = np.where(p_jk > 0, np.log2(p_jk), 0.0)
    h_joint = -(p_jk * lp_jk).sum(axis=(1, 2))
    h_phi_given_kind = h_joint - h_kind
    h_kind_given_phi = h_joint - h_phi
    return h_phi, h_kind, h_phi_given_kind, h_kind_given_phi


def analyse(cache_path, taxonomy_size=8, n_boot=2000, seed=0):
    data = dedupe_functions(torch.load(cache_path, weights_only=False))
    types, m = get_taxonomy(taxonomy_size)
    inv = {v: k for k, v in m.items()}
    P = len(types)
    K = NUM_AST_KINDS

    fn_rows = []
    by_kind = collections.defaultdict(collections.Counter)

    for d in data:
        if not hasattr(d, "x_kind"):
            continue
        p_arr = d.x_morph.numpy().astype(np.int64)
        k_arr = np.minimum(d.x_kind.numpy().astype(np.int64), K - 1)
        flat = np.bincount(p_arr * K + k_arr, minlength=P * K).astype(np.float32)
        fn_rows.append(flat)
        for p_v, k_v in zip(p_arr.tolist(), k_arr.tolist()):
            by_kind[k_v][p_v] += 1

    if not fn_rows:
        return None

    mat = np.stack(fn_rows, axis=0)  # (N_fn, P*K)
    n_fn = mat.shape[0]
    joint_obs = mat.sum(axis=0, dtype=np.float64).reshape(1, P, K)
    n = int(joint_obs.sum())
    if n == 0:
        return None

    h_phi_a, h_kind_a, h_cond_a, h_k_given_p_a = _entropies_from_joint(joint_obs)
    h_phi = float(h_phi_a[0])
    h_kind = float(h_kind_a[0])
    h_cond = float(h_cond_a[0])
    h_kind_given_phi = float(h_k_given_p_a[0])
    mi = h_phi - h_cond

    correct = sum(max(c.values()) for c in by_kind.values())
    determinism = correct / n

    def _ent_counter(c):
        tot = sum(c.values())
        return -sum((v / tot) * math.log2(v / tot) for v in c.values() if v) if tot else 0.0

    residual = sorted(
        ((sum(c.values()) / n) * _ent_counter(c), k, dict(c))
        for k, c in by_kind.items() if _ent_counter(c) > 0
    )
    residual.sort(reverse=True)

    # Vectorised bootstrap over functions in chunks of 250
    rng = np.random.default_rng(seed)
    fwd_boots, bwd_boots = [], []
    chunk = 250
    for start in range(0, n_boot, chunk):
        b_sz = min(chunk, n_boot - start)
        w = np.zeros((b_sz, n_fn), dtype=np.float32)
        for bi in range(b_sz):
            idx = rng.integers(0, n_fn, size=n_fn)
            w[bi] = np.bincount(idx, minlength=n_fn)
        jb = (w @ mat).astype(np.float64).reshape(b_sz, P, K)
        _, _, hc_b, hkp_b = _entropies_from_joint(jb)
        fwd_boots.append(hc_b)
        bwd_boots.append(hkp_b)

    fwd_all = np.concatenate(fwd_boots)
    bwd_all = np.concatenate(bwd_boots)
    ci_phi_given_kind = [float(np.percentile(fwd_all, 2.5)),
                         float(np.percentile(fwd_all, 97.5))]
    ci_kind_given_phi = [float(np.percentile(bwd_all, 2.5)),
                         float(np.percentile(bwd_all, 97.5))]

    return {
        "cache": os.path.basename(cache_path),
        "nodes": n,
        "functions": n_fn,
        "H_phi_given_kind_ci95": ci_phi_given_kind,
        "H_kind_given_phi_ci95": ci_kind_given_phi,
        "H_phi": h_phi,
        "H_kind": h_kind,
        "H_phi_given_kind": h_cond,
        "H_kind_given_phi": h_kind_given_phi,
        "MI_phi_kind": mi,
        "frac_phi_info_in_kind": (mi / h_phi) if h_phi else float("nan"),
        "frac_kind_info_lost": (h_kind_given_phi / h_kind) if h_kind else float("nan"),
        "determinism": determinism,
        "top_residual_kinds": [
            {"kind_id": k, "weighted_entropy": w,
             "labels": {inv.get(p, p): c for p, c in lab.items()}}
            for w, k, lab in residual[:5]
        ],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--caches", nargs="*")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--output", default="experiments/results/information_analysis.json")
    args = p.parse_args()

    caches = args.caches or sorted(glob.glob(".cache/datasets_v4/*_t8.pt"))
    out = {}
    for c in caches:
        r = analyse(c, n_boot=args.n_boot)
        if not r:
            continue
        out[r["cache"]] = r
        print(f"\n=== {r['cache']}  ({r['functions']} fn, {r['nodes']} nodes) ===")
        print(f"  H(phi)            = {r['H_phi']:.3f} bits")
        print(f"  H(kind)           = {r['H_kind']:.3f} bits")
        print(f"  H(phi | kind)     = {r['H_phi_given_kind']:.4f} bits "
              f"[{r['H_phi_given_kind_ci95'][0]:.4f}, {r['H_phi_given_kind_ci95'][1]:.4f}]")
        print(f"  H(kind | phi)     = {r['H_kind_given_phi']:.4f} bits "
              f"[{r['H_kind_given_phi_ci95'][0]:.4f}, {r['H_kind_given_phi_ci95'][1]:.4f}] "
              f"({100*r['frac_kind_info_lost']:.1f}% of kind info discarded)")
        print(f"  I(phi ; kind)     = {r['MI_phi_kind']:.3f} bits "
              f"({100*r['frac_phi_info_in_kind']:.1f}% of phi's info)")
        print(f"  phi predictable from kind alone: {100*r['determinism']:.2f}% of nodes")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
