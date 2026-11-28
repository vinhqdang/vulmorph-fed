"""
Check the manuscript's prose and submission artifacts against `experiments/results/*.json`.

The tables are generated mechanically (`emit_tables.py`), so they cannot drift.
This script extracts quoted statistics from `manuscript/latex/[0-6]_*.tex`,
verifies every number against the JSON result artifacts, checks that every
experiment cell has 10/10 matched folds, and verifies JSS Highlights character
limits (<= 85 characters including spaces per bullet).

Exit status is non-zero if any check fails.
"""

import json
import re
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "experiments" / "results"
LATEX = ROOT / "manuscript" / "latex"
SUBMISSION = ROOT / "manuscript" / "submission"


def load(name):
    p = RESULTS / name
    return json.load(open(p)) if p.exists() else {}


def build_facts():
    """Every number the prose is allowed to quote, keyed by a canonical name."""
    facts = {}
    rep = load("representation_analysis.json")
    core = load("core_bigvul.json")
    gran = load("granularity_analysis.json")
    info = load("information_analysis.json")
    phitype = load("phitype_eval.json")
    corpus_stats = load("corpus_stats.json")

    def add(key, val):
        facts[key] = float(val)

    # RQ1 facts
    if phitype:
        add("rq1.weighted_accuracy", phitype["weighted_accuracy"])
        add("rq1.macro_precision", phitype["macro_precision"])
        add("rq1.macro_recall", phitype["macro_recall"])
        add("rq1.n_names", phitype["n_names"])

    # Corpus stats & node distribution facts
    total_fn = 0
    for c_key, c_val in corpus_stats.items():
        if c_key == "_node_dist_bigvul":
            for t_name, share in c_val.items():
                add(f"nodedist.bigvul.{t_name}", share)
            continue
        if c_key.startswith("_"):
            continue
        add(f"corpus.{c_key}.n", c_val["n"])
        add(f"corpus.{c_key}.prev", c_val["prev"])
        add(f"corpus.{c_key}.projects", c_val["projects"])
        add(f"corpus.{c_key}.top2_share", c_val["top2_share"])
        total_fn += int(c_val["n"])
    if total_fn:
        add("corpus.total_fn", total_fn)

    # Per-cell paired differences, CIs, and RQ3 summary across 9 cells
    kind_auc_diffs = []
    kind_auc_wins = 0
    kind_auc_total_folds = 0
    for stem_metric, cells in rep.items():
        stem, metric = stem_metric.rsplit(":", 1)
        for cell, s in cells.items():
            bb, mode = cell.split("|")
            base = f"{stem}.{bb}.{mode}.{metric}"
            add(f"{base}.diff", s["diff"])
            add(f"{base}.lo", s["lo"])
            add(f"{base}.hi", s["hi"])
            add(f"{base}.p", s["p_two_sided"])
            if metric == "auc" and mode == "kind":
                kind_auc_diffs.append(float(s["diff"]))
                kind_auc_wins += int(s["wins"])
                kind_auc_total_folds += int(s["n_folds"])
    if kind_auc_diffs:
        add("rq3.kind.auc.min_diff", min(kind_auc_diffs))
        add("rq3.kind.auc.max_diff", max(kind_auc_diffs))
        add("rq3.kind.auc.total_wins", kind_auc_wins)
        add("rq3.kind.auc.total_folds", kind_auc_total_folds)

    # Absolute per-mode means and stds on BigVul GGNN
    for key, cell in core.items():
        if key.count("|") != 1:
            continue
        mode, bb = key.split("|")
        for metric in ("auc", "auprc"):
            if cell.get(metric):
                add(f"core_bigvul.{bb}.{mode}.{metric}.mean",
                    float(np.mean(cell[metric])))
                add(f"core_bigvul.{bb}.{mode}.{metric}.std",
                    float(np.std(cell[metric])))

    # Granularity facts (both standalone op and combined op_kind)
    by_mode = gran.get("by_mode") or {}
    for m_key, t_map in by_mode.items():
        for t, e in t_map.items():
            for metric in ("auc", "auprc"):
                if metric in e:
                    add(f"gran.{m_key}.{t}.{metric}.diff", e[metric]["diff"])
                    add(f"gran.{m_key}.{t}.{metric}.p", e[metric]["p_two_sided"])

    # Information-theoretic facts
    seen = set()
    total_nodes = 0
    for cache, r in info.items():
        c_name = cache.split("_")[0]
        if c_name in seen:
            continue
        seen.add(c_name)
        total_nodes += int(r["nodes"])
        add(f"info.{c_name}.H_phi_given_kind", r["H_phi_given_kind"])
        add(f"info.{c_name}.H_kind_given_phi", r["H_kind_given_phi"])
        add(f"info.{c_name}.determinism_pct", 100.0 * r["determinism"])
        add(f"info.{c_name}.frac_phi_in_kind_pct", 100.0 * r["frac_phi_info_in_kind"])
        add(f"info.{c_name}.frac_kind_lost_pct", 100.0 * r["frac_kind_info_lost"])
    if total_nodes:
        add("info.total_nodes", total_nodes)
    return facts


# (regex with capture group 1 for the quoted number, fact key, tolerance)
CLAIMS = [
    # Abstract & RQ3 headline range and fold wins
    (r"\(\$\+0\.054\$ to \$\+(0\.\d+)\$\s*pooled", "rq3.kind.auc.max_diff", 1e-3),
    (r"\(\$\+(0\.\d+)\$ to \$\+0\.136\$\s*pooled", "rq3.kind.auc.min_diff", 1e-3),
    (r"winning (\d+)\s*of 90", "rq3.kind.auc.total_wins", 1e-1),

    # RQ1 static-analysis audit
    (r"stratified sample of\s*\$(\d+)\$ callee names", "rq1.n_names", 1e-1),
    (r"call-site-weighted accuracy\s*of \$(0\.\d+)\$", "rq1.weighted_accuracy", 1e-3),
    (r"macro precision of \$(0\.\d+)\$", "rq1.macro_precision", 1e-3),
    (r"macro recall of \$(0\.\d+)\$", "rq1.macro_recall", 1e-3),

    # Corpus statistics & node skew
    (r"BigVul \(\$(\d+)\$ projects\)", "corpus.bigvul.projects", 1e-1),
    (r"DiverseVul \(\$(\d+)\$ projects\)", "corpus.diversevul.projects", 1e-1),
    (r"PrimeVul \(\$(\d+)\$\s*projects\)", "corpus.primevul.projects", 1e-1),
    (r"MEMORY\\_ACCESS\} accounts for (?:just |only )?\$(0\.\d+)\\%\$", "nodedist.bigvul.MEMORY_ACCESS", 5e-3),
    (r"UNKNOWN\}, \$(75\.\d+)\\%\$", "nodedist.bigvul.UNKNOWN", 1e-2),

    # RQ2 BigVul GGNN means, stds, and bootstrap diffs
    (r"raises mean ROC-AUC from \$(0\.\d+) \\pm 0\.065\$", "core_bigvul.ggnn.lexical.auc.mean", 1e-3),
    (r"to\s*\$(0\.\d+) \\pm 0\.040\$", "core_bigvul.ggnn.kind.auc.mean", 1e-3),
    (r"pooled cluster-bootstrap gain of \$\+(0\.\d+)\$\s*\$\[\+0\.014", "core_bigvul.ggnn.kind.auc.diff", 1e-3),
    (r"achieves \$(0\.\d+) \\pm 0\.059\$ AUC", "core_bigvul.ggnn.normalized.auc.mean", 1e-3),
    (r"Standalone \$\\phi_8\$ \(\$(0\.\d+) \\pm 0\.051\$ AUC", "core_bigvul.ggnn.op.auc.mean", 1e-3),
    (r"\$(0\.\d+) \\pm 0\.057\$ AUC, pooled \$\\Delta\$AUC \$\+0\.086\$", "core_bigvul.ggnn.kind_proj9.auc.mean", 1e-3),
    (r"pooled \$\\Delta\$AUC \$\+(0\.\d+)\$ \$\[\+0\.042, \+0\.130\]\$", "core_bigvul.ggnn.kind_proj9.auc.diff", 1e-3),

    # RQ2b exact bidirectional entropies
    (r"H\(\\phi_8 \\mid \\kappa\)\$ equals \$(0\.\d+)\$, \$0\.060\$, \$0\.060\$, and \$0\.061\$", "info.bigvul.H_phi_given_kind", 1e-3),
    (r"equals \$0\.054\$, \$0\.060\$, \$0\.060\$, and \$(0\.\d+)\$", "info.devign.H_phi_given_kind", 1e-3),
    (r"deterministic function of \$\\kappa\(v\)\$ for \$(98\.\d+)\\%\$ of AST nodes on\s*BigVul", "info.bigvul.determinism_pct", 1e-1),
    (r"H\(\\kappa \\mid \\phi_8\)\$\s*equals \$(3\.\d+)\$ bits on BigVul", "info.bigvul.H_kind_given_phi", 1e-3),

    # RQ4 granularity diffs
    (r"refining \$\|\\mathcal\{T\}\| = 8 \\to 16\$ shifts\s*pooled AUC by \$(-0\.\d+)\$", "gran.op.16.auc.diff", 1e-3),
    (r"8 \\to 32\$ by\s*\$\+(0\.\d+)\$ \$\[-0\.039", "gran.op.32.auc.diff", 1e-3),
    (r"refining \$8 \\to 16\$ shifts pooled AUC by \$\+(0\.\d+)\$ \$\[-0\.018", "gran.op_kind.16.auc.diff", 1e-3),
    (r"8 \\to 32\$ by \$\+(0\.\d+)\$ \$\[-0\.016", "gran.op_kind.32.auc.diff", 1e-3),
]


def check_fold_symmetry():
    failures = []
    for fname in ("core_bigvul.json", "backbone_bigvul.json",
                  "core_diversevul.json", "core_primevul.json",
                  "taxonomy_t16.json", "taxonomy_t32.json"):
        d = load(fname)
        if not d:
            failures.append(f"MISSING result artifact: {fname}")
            continue
        cells = {k: len(v["folds"]) for k, v in d.items()
                 if "|" in k and isinstance(v, dict) and "folds" in v}
        bad = {k: n for k, n in cells.items() if n != 10}
        if bad:
            failures.append(f"INCOMPLETE folds in {fname}: {bad}")
    return failures


def check_highlights():
    failures = []
    hp = SUBMISSION / "highlights.tex"
    if not hp.exists():
        return ["MISSING manuscript/submission/highlights.tex"]
    items = re.findall(r"\\item\s+(.+)", hp.read_text())
    if not (3 <= len(items) <= 5):
        failures.append(f"JSS Highlights must have 3-5 bullets, found {len(items)}")
    for i, raw in enumerate(items, 1):
        clean = raw.strip().replace("\\%", "%")
        if len(clean) > 85:
            failures.append(
                f"Highlight #{i} exceeds 85 chars ({len(clean)} chars): '{clean}'"
            )
    return failures


def main():
    tex_files = sorted(p.name for p in LATEX.glob("[0-9]_*.tex"))
    text = "\n".join((LATEX / f).read_text() for f in tex_files)
    facts = build_facts()

    failures = []
    failures.extend(check_fold_symmetry())
    failures.extend(check_highlights())

    checked = 0
    for pattern, key, tol in CLAIMS:
        m = re.search(pattern, text)
        if not m:
            failures.append(f"NOT FOUND in prose: /{pattern}/ (claim for {key})")
            continue
        if key not in facts:
            failures.append(f"NO DATA for {key} (matched '{m.group(0)[:45]}')")
            continue
        quoted = float(m.group(1).replace(",", ""))
        actual = facts[key]
        checked += 1
        if abs(quoted - actual) > tol:
            failures.append(
                f"MISMATCH {key}: prose says {quoted}, data says {actual:.4f} "
                f"(tolerance {tol})"
            )

    print(f"checked {checked} quoted prose statistics against "
          f"{len(facts)} JSON facts (+ 10-fold symmetry + JSS highlights)")
    if failures:
        print("\nFAILURES:")
        for f in failures:
            print(f"  {f}")
        return 1
    print("all checked statistics, fold counts, and submission highlights agree!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
