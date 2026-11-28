"""
Controlled representation x backbone factorial experiment.

Trains every requested combination of node-feature mode and GNN backbone under
an identical protocol on repeated project-level GroupKFold splits, fitting
token vocabularies (`lexical` and `normalized`) strictly on the training
projects of each fold so held-out test repositories never influence vocabulary
construction.

Mini-batches for all `epochs` are pre-collated once per fold on the target
device so every `(mode, backbone)` cell sees the exact same mini-batch sequence
and avoids redundant Python graph-collation overhead.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from torch_geometric.loader import DataLoader as PyGDataLoader

from data.loaders.ast_graphs import (
    NUM_AST_KINDS, fit_token_vocab, apply_token_vocab,
)
from data.loaders.real_datasets import dedupe_functions
from data.morphology import get_taxonomy
from experiments.common import load_graphs
from models.encoders import RepresentationModel, FEATURE_MODES, BACKBONES
from utils.protocol import project_group_kfold, trivial_all_positive


def train_eval_prebatched(model, train_epochs, val_batches, pos_w, device, lr):
    """Fixed training and inference protocol shared by every cell of the grid."""
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    for epoch_batches in train_epochs:
        model.train()
        for batch in epoch_batches:
            opt.zero_grad(set_to_none=True)
            logits, _, _ = model(batch)
            bce(logits.squeeze(-1), batch.y).backward()
            opt.step()

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in val_batches:
            logits, _, _ = model(batch)
            ys.append(batch.y.detach().cpu().numpy())
            ps.append(torch.sigmoid(logits.squeeze(-1)).detach().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def _resolve_out_path(output_arg: str, dataset: str) -> Path:
    if not output_arg:
        return Path(__file__).parent / "results" / f"representation_{dataset}.json"
    p = Path(output_arg)
    return p if p.is_absolute() else Path.cwd() / p


def main():
    p = argparse.ArgumentParser(description="Representation x backbone study")
    p.add_argument("--dataset", type=str, default="bigvul")
    p.add_argument("--max_samples", type=int, default=8000)
    p.add_argument("--taxonomy_size", type=int, default=8)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--n_repeats", type=int, default=2)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--embed_dim", type=int, default=64)
    p.add_argument("--vocab_size", type=int, default=10000)
    p.add_argument("--num_layers", type=int, default=2)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--modes", type=str, default=",".join(FEATURE_MODES))
    p.add_argument("--backbones", type=str, default=",".join(BACKBONES))
    p.add_argument("--output", type=str, default=None)
    args = p.parse_args()

    modes = [m for m in args.modes.split(",") if m]
    backbones = [b for b in args.backbones.split(",") if b]

    data = load_graphs(args.dataset, args.max_samples, args.taxonomy_size)
    data = dedupe_functions(data)
    num_op_types = len(get_taxonomy(args.taxonomy_size)[0])

    out_path = _resolve_out_path(args.output, args.dataset)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = json.load(open(out_path)) if out_path.exists() else {}

    folds = list(project_group_kfold(data, args.n_splits, args.n_repeats))
    print(f"{args.dataset} (|T|={args.taxonomy_size}): "
          f"{len(data)} deduped functions, {len(folds)} folds", flush=True)
    if folds:
        fr = [f[2]["test_fraction"] for f in folds]
        sh = [f[2]["largest_test_project_share"] for f in folds]
        excl = folds[0][2]["excluded_projects"]
        print(f"  test fraction {min(fr):.3f}-{max(fr):.3f}; "
              f"largest test project share {min(sh):.2f}-{max(sh):.2f}; "
              f"train-only mega-projects: {excl}", flush=True)
        results["_folds"] = [f[2] for f in folds]

    results["_trivial"] = [
        trivial_all_positive([float(data[i].y[0]) for i in te])
        for _, te, _ in folds
    ]

    for fi, (tr, te, info) in enumerate(folds):
        need_cells = [
            (mode, bb) for mode, bb in itertools.product(modes, backbones)
            if fi not in results.get(f"{mode}|{bb}", {}).get("folds", [])
        ]
        if not need_cells:
            continue

        if any(m == "lexical" for m, _ in need_cells):
            v_lex = fit_token_vocab(data, tr, field="lex_tokens",
                                    max_vocab=args.vocab_size)
            apply_token_vocab(data, v_lex, field="lex_tokens", attr="x_lex")
        if any(m == "normalized" for m, _ in need_cells):
            v_norm = fit_token_vocab(data, tr, field="norm_tokens",
                                     max_vocab=args.vocab_size)
            apply_token_vocab(data, v_norm, field="norm_tokens", attr="x_norm")

        def _slim_graphs(indices):
            out = []
            for idx in indices:
                src_d = data[idx]
                g = src_d.__class__(
                    x_lex=src_d.x_lex,
                    x_norm=getattr(src_d, "x_norm", src_d.x_lex),
                    x_morph=src_d.x_morph,
                    x_kind=src_d.x_kind,
                    edge_index=src_d.edge_index,
                    y=src_d.y,
                    num_nodes=int(src_d.num_nodes),
                )
                out.append(g.to(args.device))
            return out

        train_data = _slim_graphs(tr)
        test_data = _slim_graphs(te)
        groups = [getattr(data[i], "project", "?") for i in te]

        n_pos = sum(1 for i in tr if float(data[i].y[0]) == 1.0)
        n_neg = len(tr) - n_pos
        pos_w = torch.tensor([n_neg / max(1, n_pos)],
                             device=args.device).clamp(max=20.0)

        # Pre-collate mini-batches once per fold so every cell sees identical
        # mini-batch sequences at pure CUDA speed.
        torch.manual_seed(2000 + fi)
        np.random.seed(2000 + fi)
        tl = PyGDataLoader(train_data, batch_size=args.batch_size, shuffle=True)
        train_epochs = [list(tl) for _ in range(args.epochs)]
        val_batches = list(PyGDataLoader(test_data, batch_size=256, shuffle=False))

        for mode, bb in itertools.product(modes, backbones):
            key = f"{mode}|{bb}"
            cell = results.setdefault(key, {"auc": [], "auprc": [], "folds": []})
            if fi in cell["folds"]:
                continue
            torch.manual_seed(1000 + fi)
            np.random.seed(1000 + fi)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(1000 + fi)
            model = RepresentationModel(
                feature_mode=mode, backbone=bb, vocab_size=args.vocab_size,
                num_op_types=num_op_types, num_kinds=NUM_AST_KINDS,
                embed_dim=args.embed_dim, hidden_dim=args.hidden_dim,
                num_layers=args.num_layers)
            y, s = train_eval_prebatched(model, train_epochs, val_batches,
                                         pos_w, args.device, args.lr)
            auc = roc_auc_score(y, s) if len(np.unique(y)) > 1 else 0.5
            ap = average_precision_score(y, s) if len(np.unique(y)) > 1 else 0.0
            cell["auc"].append(float(auc))
            cell["auprc"].append(float(ap))
            cell["folds"].append(fi)
            cell.setdefault("scores", {})[str(fi)] = {
                "y": [float(v) for v in y],
                "s": [float(v) for v in s],
                "groups": list(groups),
            }
            print(f"  fold {fi:>2} {key:<18} AUC={auc:.4f} AUPRC={ap:.4f}",
                  flush=True)
            with open(out_path, "w") as f:
                json.dump(results, f)

        with open(out_path, "w") as f:
            json.dump(results, f)

    print(f"\nSaved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
