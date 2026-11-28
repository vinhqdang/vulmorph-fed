# What Should a Program Graph Node Carry? Controlled Empirical and Information-Theoretic Analysis for Cross-Project Vulnerability Detection

> Fully reproducible empirical software engineering artifact: every table and figure in the manuscript is generated mechanically from `experiments/results/*.json` via `experiments/run_all.sh`, and every quoted statistic in the manuscript prose is verified automatically by `experiments/check_manuscript.py`.

---

## Overview

This repository contains the source code, static-analysis benchmark, fold-level result artifacts, and manuscript sources for **"What Should a Program Graph Node Carry? Controlled Empirical and Information-Theoretic Analysis for Cross-Project Vulnerability Detection"** (prepared for *Journal of Systems and Software*).

### Summary of Findings
- **Universal cross-project gain from parser grammar kinds ($\kappa$):** Across **9 out of 9** `(BigVul, DiverseVul, PrimeVul) × (GGNN, GAT, GIN)` cells (10 matched project-disjoint folds per cell, 500 trained models total), replacing raw C lexical tokens with `tree-sitter` grammar node kinds improves cross-project ROC-AUC by **$+0.054$ to $+0.136$** pooled $\Delta$AUC (95% project-cluster bootstrap CIs excluding zero in all 9/9 cells with 10/10 seed stability, winning 86 of 90 individual folds).
- **Capacity and normalization controls:** Grammar kinds $\kappa$ match or exceed Type-2 `VAR`/`FUN` alpha-renaming without lexer heuristics, API allow-lists, or per-fold vocabularies, and projecting $\kappa$ through a rank-9 linear bottleneck (`kind_proj9`, matching the 9-class rank ceiling of $\phi_8$) achieves **$+0.086$** $\Delta$AUC ($p < 0.001$) on BigVul.
- **Exact bidirectional entropy explanation of taxonomy failure:** Across $31{,}004$ deduplicated functions ($3.48$M AST nodes), our hand-crafted operation taxonomy $\phi_8$ is **$97.6\%\text{--}98.4\%$** deterministically predictable from $\kappa$ ($H(\phi_8 \mid \kappa) \in [0.054, 0.061]$ bits) while discarding **$67.4\%\text{--}68.8\%$** of $\kappa$'s syntactic information ($H(\kappa \mid \phi_8) \in [2.981, 3.095]$ bits), explaining why $\kappa + \phi_8$ never improves upon $\kappa$ and why refining $|\mathcal{T}| \in \{8, 16, 32\}$ yields zero significant gain.
- **Static-analysis validation:** Auditing $\phi$ on 212 stratified callees from Devign ($0.976$ call-site-weighted accuracy, $0.976$ macro precision, $0.938$ macro recall) exposed three preprocessing defects invisible to downstream GNN metrics.

---

## Repository Structure

```
vulmorph-fed/
├── data/
│   ├── morphology.py             # Nested operation taxonomies (|T| ∈ {8, 16, 32}) & embeddings
│   └── loaders/
│       ├── ast_graphs.py         # tree-sitter C graph builder (lexical, VAR/FUN, kind, phi)
│       ├── api_classes.py        # Two-stage standard-library & component callee classifier
│       └── real_datasets.py      # Seeded loaders (BigVul, DiverseVul, PrimeVul, Devign) & dedup
├── models/
│   └── encoders.py               # Controlled RepresentationModel (6 modes × GGNN, GAT, GIN)
├── utils/
│   └── protocol.py               # Iterative mega-project GroupKFold & fast cluster bootstrap
├── experiments/
│   ├── run_all.sh                # Master pipeline (experiments, tables, figures, fact-check, PDF)
│   ├── compute_corpus_stats.py   # Computes corpus statistics & AST node distributions
│   ├── annotate_goldset.py       # Evaluates phi static analysis on 212 annotated callees (RQ1)
│   ├── run_representation.py     # Leakage-free 10-fold GNN evaluation (RQ2, RQ3, RQ4)
│   ├── analyze_representation.py # 10-seed, 2,000-draw project-cluster bootstrap inference
│   ├── analyze_granularity.py    # Paired |T| ∈ {8, 16, 32} granularity inference (RQ4)
│   ├── analyze_information.py    # Exact H(phi|kappa) & H(kappa|phi) bootstrap entropies (RQ2b)
│   ├── emit_tables.py            # Generates manuscript/latex/tab_*.tex from JSON artifacts
│   ├── make_figures.py           # Generates forest & redundancy PDF/PNG plots
│   ├── check_manuscript.py       # Automated prose-vs-JSON consistency verifier
│   └── results/                  # Complete 10-fold JSON artifacts backing all tables/figures
└── manuscript/
    ├── figures/                  # Generated publication figures
    ├── latex/                    # Double-blind Elsevier elsarticle LaTeX sources
    └── submission/               # JSS title page, highlights, and cover letter
```

---

## Reproducing Tables, Figures, and Manuscript Verification

```bash
# Install dependencies
pip install -r requirements.txt

# Regenerate all statistical summaries, LaTeX tables, figures, run prose fact-checks, and compile PDF:
bash experiments/run_all.sh --tables-only

# Run the complete training + analysis pipeline from scratch (CUDA recommended):
bash experiments/run_all.sh cuda
```
