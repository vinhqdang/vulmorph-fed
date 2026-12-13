"""Train the main study's GGNN on one node-label view for one fold."""
import json, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
sys.path.insert(0, "experiments")
from run_representation import train_eval
from models.encoders import RepresentationModel
from data.loaders.ast_graphs import NUM_AST_KINDS

corpus, view, fold = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = Path(f"experiments/pilot/runs/{corpus}_{view}_f{fold}.json")
if out.exists():
    sys.exit(0)
torch.set_num_threads(1)
D = torch.load(f"experiments/pilot/{corpus}_views.pt", weights_only=False)
graphs, V, f = D["graphs"], D["views"][view], D["folds"][fold]
tr, te = f["train"], f["test"]

def fold_remap(ids_list, train_idx, cap=10000, min_count=2):
    n = max(int(t.max()) for t in ids_list) + 1
    cnt = torch.zeros(n, dtype=torch.long)
    for i in train_idx:
        cnt += torch.bincount(ids_list[i], minlength=n)
    keep = torch.nonzero(cnt >= min_count).squeeze(-1)
    keep = keep[torch.argsort(-cnt[keep])][:cap - 1]
    remap = torch.zeros(n, dtype=torch.long)
    remap[keep] = torch.arange(1, len(keep) + 1)
    return remap, len(keep) + 1

remap, nv = fold_remap(V, tr)
data = []
for i, g in enumerate(graphs):
    h = g.clone()
    h.x_kind = remap[V[i]]
    h.y = torch.tensor([float(D["y"][i])])
    data.append(h)
torch.manual_seed(1000 + fold); np.random.seed(1000 + fold)
model = RepresentationModel("kind", "ggnn", vocab_size=10, num_op_types=9,
                            num_kinds=NUM_AST_KINDS)
model.features.emb = nn.Embedding(nv, 64)
t0 = time.time()
y, p = train_eval(model, [data[i] for i in tr], [data[i] for i in te],
                  epochs=10, batch_size=64, lr=1e-3)
out.parent.mkdir(parents=True, exist_ok=True)
json.dump({"corpus": corpus, "view": view, "fold": fold, "auc": roc_auc_score(y, p),
           "n_symbols": nv, "seconds": time.time() - t0,
           "y": y.tolist(), "p": p.tolist()}, open(out, "w"))
print(view, fold, round(roc_auc_score(y, p), 4), round(time.time() - t0))
