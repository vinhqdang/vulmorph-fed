"""
Compute exact corpus properties and node-type distributions directly from the
parsed AST corpora (BigVul, DiverseVul, PrimeVul, Devign) and export
`experiments/results/corpus_stats.json`.
"""

import collections
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.loaders.real_datasets import dedupe_functions
from data.morphology import get_taxonomy
from experiments.common import load_graphs

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def summarize_corpus(dataset: str, max_samples: int = 8000):
    raw = load_graphs(dataset, max_samples=max_samples, taxonomy_size=8)
    dedup = dedupe_functions(raw)
    n_raw = len(raw)
    n = len(dedup)
    n_pos = sum(1 for d in dedup if float(d.y[0]) == 1.0)
    projs = collections.Counter(getattr(d, "project", "unknown") for d in dedup)
    top2 = sum(c for _, c in projs.most_common(2))
    avg_nodes = sum(int(d.num_nodes) for d in dedup) / max(1, n)
    avg_edges = sum(int(d.edge_index.size(1)) for d in dedup) / max(1, n)
    dup_pct = 100.0 * (n_raw - n) / max(1, n_raw)
    return dedup, {
        "n_raw": n_raw,
        "n": n,
        "dup_pct": round(dup_pct, 2),
        "prev": n_pos / max(1, n),
        "projects": len(projs),
        "top2_share": 100.0 * top2 / max(1, n),
        "top2_names": [p for p, _ in projs.most_common(2)],
        "nodes": avg_nodes,
        "edges": avg_edges,
    }


def node_distribution(graphs, taxonomy_size: int = 8):
    types, _ = get_taxonomy(taxonomy_size)
    cnt = collections.Counter()
    for d in graphs:
        cnt.update(d.x_morph.tolist())
    tot = max(1, sum(cnt.values()))
    return {types[idx]: 100.0 * c / tot for idx, c in cnt.items()}


def main():
    stats = {}
    for ds in ("bigvul", "diversevul", "primevul", "devign"):
        dedup, s = summarize_corpus(ds, max_samples=8000)
        stats[ds] = s
        print(f"  {ds:<12} n={s['n']} (dup {s['dup_pct']:.1f}%) "
              f"prev={s['prev']:.3f} projs={s['projects']} "
              f"top2={s['top2_share']:.1f}% ({s['top2_names']}) "
              f"nodes/edges={s['nodes']:.0f}/{s['edges']:.0f}")
        if ds == "bigvul":
            stats["_node_dist_bigvul"] = node_distribution(dedup, 8)

    out_path = RESULTS_DIR / "corpus_stats.json"
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
