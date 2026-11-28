"""
Generate publication-quality manuscript figures directly from `experiments/results/*.json`.

  fig_representation_forest.pdf : Paired ΔAUC vs lexical node features with
      95% project-cluster bootstrap CIs across all corpus x backbone cells.
  fig_redundancy.pdf            : Two-directional conditional entropy summary
      (H(phi|kappa) added vs H(kappa|phi) discarded) across all four corpora.
"""

import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).parent / "results"
FIGURES = Path(__file__).parent.parent / "manuscript" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.labelsize": 10.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "figure.autolayout": True,
})

MODE_LABEL = {
    "op": "Operation type ($\\phi_8$)",
    "normalized": "Anonymised (VAR/FUN)",
    "kind": "Grammar kind ($\\kappa$)",
    "op_kind": "Operation + kind ($\\kappa + \\phi_8$)",
}
COLOUR = {
    "op": "#9e9e9e",
    "normalized": "#e68613",
    "kind": "#1f78b4",
    "op_kind": "#33a02c",
}


def load(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else None


def forest():
    """Paired difference vs lexical, with bootstrap CIs, per corpus x backbone."""
    analysis = load("representation_analysis.json")
    if not analysis:
        print("  no representation_analysis.json; run analyze_representation.py")
        return

    pretty = {
        "core_bigvul": "BigVul",
        "backbone_bigvul": "BigVul",
        "core_diversevul": "DiverseVul",
        "core_primevul": "PrimeVul",
    }
    rows = []
    for key, cells in analysis.items():
        stem, metric = key.rsplit(":", 1)
        if metric != "auc" or stem not in pretty:
            continue
        corpus = pretty[stem]
        for cell, s in cells.items():
            backbone, mode = cell.split("|")
            if mode not in MODE_LABEL:
                continue
            rows.append((corpus, backbone.upper(), mode,
                         s["diff"], s["lo"], s["hi"], s["p_two_sided"]))
    if not rows:
        print("  no AUC cells found")
        return

    corpus_order = {"BigVul": 0, "DiverseVul": 1, "PrimeVul": 2}
    bb_order = {"GGNN": 0, "GAT": 1, "GIN": 2}
    mode_order = ["op", "normalized", "kind", "op_kind"]

    groups = sorted({(r[0], r[1]) for r in rows},
                    key=lambda t: (corpus_order.get(t[0], 9), bb_order.get(t[1], 9)))

    fig, ax = plt.subplots(figsize=(7.8, 9.6))
    y = 0.0
    yticks, yticklabels = [], []
    legend_handles = {}

    for corp, bb in groups:
        for mode in mode_order:
            m = [r for r in rows if r[0] == corp and r[1] == bb and r[2] == mode]
            if not m:
                continue
            _, _, _, d, lo, hi, _ = m[0]
            line, = ax.plot([lo, hi], [y, y], color=COLOUR[mode], lw=2.0,
                            solid_capstyle="round")
            pt, = ax.plot([d], [y], "o", color=COLOUR[mode], ms=5.0,
                          markeredgecolor="white", markeredgewidth=0.6)
            if mode not in legend_handles:
                legend_handles[mode] = pt
            sig = "" if (lo > 0 or hi < 0) else " (n.s.)"
            ax.text(hi + 0.003, y, f"{d:+.3f}{sig}", va="center", fontsize=7.6,
                    color="#222222")
            yticks.append(y)
            yticklabels.append(f"{corp} / {bb} — {MODE_LABEL[mode]}")
            y += 0.85
        y += 0.42

    all_hi = max(r[5] for r in rows)
    all_lo = min(r[4] for r in rows)
    ax.set_xlim(min(-0.06, all_lo - 0.015), all_hi + 0.065)
    ax.axvline(0, color="#555555", lw=1.0, ls="--")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels)
    ax.invert_yaxis()
    ax.set_xlabel(r"Paired $\Delta$AUC vs lexical node features (95% project-cluster bootstrap CI)")
    ax.set_title("Cross-project representation effect across corpora and GNN backbones")
    ax.grid(axis="x", ls=":", alpha=0.5)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    out = FIGURES / "fig_representation_forest.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  wrote {out.name} ({len(yticks)} rows)")


def redundancy():
    """Two-directional information diagnostic across all four corpora."""
    info = load("information_analysis.json")
    if not info:
        print("  no information_analysis.json; run analyze_information.py")
        return

    pretty = {
        "bigvul": "BigVul",
        "diversevul": "DiverseVul",
        "primevul": "PrimeVul",
        "devign": "Devign",
    }
    by_key = {}
    for cache, r in info.items():
        k = cache.split("_")[0].lower()
        if k in pretty and k not in by_key:
            by_key[k] = r

    names, h_add, h_lost, det = [], [], [], []
    for k in ("bigvul", "diversevul", "primevul", "devign"):
        if k not in by_key:
            continue
        r = by_key[k]
        names.append(pretty[k])
        h_add.append(r["H_phi_given_kind"])
        h_lost.append(r["H_kind_given_phi"])
        det.append(100.0 * r["determinism"])
    if not names:
        return

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.1))
    x = np.arange(len(names))
    w = 0.36

    b1 = a1.bar(x - w / 2, h_add, w, color="#1f78b4", edgecolor="black", lw=0.6,
                label=r"$H(\phi_8 \mid \kappa)$ added")
    b2 = a1.bar(x + w / 2, h_lost, w, color="#d95f02", edgecolor="black", lw=0.6,
                label=r"$H(\kappa \mid \phi_8)$ discarded")
    a1.set_xticks(x)
    a1.set_xticklabels(names)
    a1.set_ylabel("Conditional entropy (bits)")
    a1.set_title("Asymmetric information exchange:\nnear-zero added vs ~3 bits discarded")
    a1.legend(frameon=False, fontsize=8.2, loc="upper right")
    for xi, v in zip(x - w / 2, h_add):
        a1.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    for xi, v in zip(x + w / 2, h_lost):
        a1.text(xi, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8)
    a1.set_ylim(0, max(h_lost) * 1.28)

    a2.bar(x, det, 0.52, color="#33a02c", edgecolor="black", lw=0.6)
    a2.axhline(100, color="#666666", ls="--", lw=1)
    a2.set_xticks(x)
    a2.set_xticklabels(names)
    a2.set_ylabel("% of AST nodes")
    a2.set_title("Deterministic predictability of\n$\\phi_8$ from grammar kind $\\kappa$ alone")
    for xi, v in zip(x, det):
        a2.text(xi, v - 8, f"{v:.1f}%", ha="center", va="center",
                fontsize=8.5, color="white", fontweight="bold")
    a2.set_ylim(0, 108)

    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", ls=":", alpha=0.5)

    out = FIGURES / "fig_redundancy.pdf"
    plt.savefig(out, bbox_inches="tight")
    plt.savefig(out.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  wrote {out.name}")


if __name__ == "__main__":
    print("Generating figures:")
    forest()
    redundancy()
