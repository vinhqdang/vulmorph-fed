#!/bin/bash
# Master reproduction pipeline for the manuscript.
#
#   bash experiments/run_all.sh [DEVICE]
#
# Regenerates all figures, LaTeX tables, consistency checks, and the compiled
# manuscript PDF from existing JSON artifacts without re-training:
#
#   bash experiments/run_all.sh --tables-only

set -euo pipefail
cd "$(dirname "$0")/.."

DEVICE="${1:-cpu}"
TABLES_ONLY=0
[ "${1:-}" = "--tables-only" ] && { TABLES_ONLY=1; DEVICE=cpu; }

LOG=experiments/logs
mkdir -p "$LOG" experiments/results

COMMON="--max_samples 8000 --n_splits 5 --n_repeats 2 --epochs 10 --device $DEVICE"

if [ "$TABLES_ONLY" -eq 0 ]; then
  echo "=== Corpus properties & RQ1 static-analysis evaluation ==="
  python3 experiments/annotate_goldset.py \
      --output experiments/results/phitype_eval.json > "$LOG/phitype.log" 2>&1
  python3 experiments/compute_corpus_stats.py > "$LOG/corpus_stats.log" 2>&1

  echo "=== RQ2: six node representations on BigVul (GGNN, 10 matched folds) ==="
  python3 experiments/run_representation.py --dataset bigvul $COMMON \
      --modes lexical,normalized,op,kind,kind_proj9,op_kind --backbones ggnn \
      --output experiments/results/core_bigvul.json > "$LOG/core_bigvul.log" 2>&1

  echo "=== RQ3: 3 corpora x 3 GNN backbones (10 matched folds per cell) ==="
  python3 experiments/run_representation.py --dataset bigvul $COMMON \
      --modes lexical,normalized,op,kind,op_kind --backbones gat,gin \
      --output experiments/results/backbone_bigvul.json > "$LOG/backbone_bigvul.log" 2>&1

  python3 experiments/run_representation.py --dataset diversevul $COMMON \
      --modes lexical,normalized,op,kind,op_kind --backbones ggnn,gat,gin \
      --output experiments/results/core_diversevul.json > "$LOG/core_diversevul.log" 2>&1

  python3 experiments/run_representation.py --dataset primevul $COMMON \
      --modes lexical,normalized,op,kind,op_kind --backbones ggnn,gat,gin \
      --output experiments/results/core_primevul.json > "$LOG/core_primevul.log" 2>&1

  echo "=== RQ4: taxonomy granularity (|T| in {8, 16, 32}, 10 matched folds) ==="
  for T in 16 32; do
    python3 experiments/run_representation.py --dataset bigvul $COMMON \
        --taxonomy_size $T --modes op,op_kind --backbones ggnn \
        --output "experiments/results/taxonomy_t${T}.json" \
        > "$LOG/taxonomy_t${T}.log" 2>&1
  done
fi

echo "=== Statistical & information-theoretic analyses ==="
python3 experiments/analyze_representation.py \
    experiments/results/core_bigvul.json \
    experiments/results/backbone_bigvul.json \
    experiments/results/core_diversevul.json \
    experiments/results/core_primevul.json \
    --n_boot 2000 --n_seeds 10 | tee "$LOG/analyze_representation.log"

python3 experiments/analyze_granularity.py | tee "$LOG/analyze_granularity.log"

if [ -d ".cache/datasets_v4" ] && { [ "$TABLES_ONLY" -eq 0 ] || [ ! -f experiments/results/information_analysis.json ]; }; then
  python3 experiments/analyze_information.py \
      --output experiments/results/information_analysis.json \
      | tee "$LOG/analyze_information.log"
fi

echo "=== Emitting LaTeX tables, figures, and verifying manuscript ==="
python3 experiments/emit_tables.py
python3 experiments/make_figures.py
python3 experiments/check_manuscript.py

echo "=== Compiling manuscript PDF ==="
( cd manuscript/latex \
  && export TEXINPUTS="..:.:" \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null \
  && bibtex main >/dev/null \
  && pdflatex -interaction=nonstopmode main.tex >/dev/null \
  && pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null ) \
  && echo "wrote manuscript/latex/main.pdf"

echo "=== DONE ==="
