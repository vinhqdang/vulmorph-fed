"""Training-free (GNN-free) metrics of a node-label view, per fold.

Pre-declared before the GNN results were seen (13 Dec 2026):
  primary   : proxy_auc  - bag-of-symbols logistic regression trained on one
              half of the TRAINING projects and scored on the other half
              (both directions averaged); no test labels are used.
  secondary : stab       - agreement of per-symbol vulnerability log-odds
              between the two training-project halves (weighted Pearson);
              ratio      - I(Y;V) / I(P;V), label vs project information;
              oov        - share of test nodes whose symbol is unseen (<2) in
              training (uses unlabeled test inputs only).
  descriptive: alphabet, H(V), H(V|kind), I(Y;V), I(P;V).
"""
import json, sys
from collections import Counter
import numpy as np, torch
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

corpus = sys.argv[1]
folds_to_use = [int(x) for x in sys.argv[2].split(",")]
D = torch.load(f"experiments/pilot/{corpus}_views.pt", weights_only=False)
y = np.array(D["y"], dtype=int); proj = np.array(D["project"])
kind = D["views"]["kind"]

def H(counter):
    c = np.array(list(counter.values()), float); p = c / c.sum()
    return float(-(p * np.log2(p)).sum())

def cond_H(a_lists, b_lists, idx):        # H(A|B) over nodes
    joint, marg = Counter(), Counter()
    for i in idx:
        for a, b in zip(a_lists[i].tolist(), b_lists[i].tolist()):
            joint[(a, b)] += 1; marg[b] += 1
    return H(joint) - H(marg)

def mi_with_label(V, labels, idx):        # node-level I(V; label)
    joint, mv, ml = Counter(), Counter(), Counter()
    for i in idx:
        for a in V[i].tolist():
            joint[(a, labels[i])] += 1; mv[a] += 1; ml[labels[i]] += 1
    return H(mv) + H(ml) - H(joint)

def bag(V, idx, nfeat):
    rows, cols, vals = [], [], []
    for r, i in enumerate(idx):
        c = Counter(V[i].tolist())
        rows += [r] * len(c); cols += list(c.keys()); vals += list(c.values())
    X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(idx), nfeat))
    X.data = np.log1p(X.data)
    return X

out = []
for view, Vraw in D["views"].items():
    for fo in folds_to_use:
        f = D["folds"][fo]; tr = np.array(f["train"]); te = np.array(f["test"])
        n = max(int(t.max()) for t in Vraw) + 1
        cnt = np.zeros(n, int)
        for i in tr: cnt += np.bincount(Vraw[i].numpy(), minlength=n)
        keep = np.nonzero(cnt >= 2)[0]
        remap = np.zeros(n, int); remap[keep] = np.arange(1, len(keep) + 1)
        V = [torch.from_numpy(remap[t.numpy()]) for t in Vraw]
        nfeat = len(keep) + 1
        te_nodes = np.concatenate([V[i].numpy() for i in te])
        oov = float((te_nodes == 0).mean())
        # project label: top 20 training projects, rest pooled
        top = {p for p, _ in Counter(proj[tr]).most_common(20)}
        plab = {i: (proj[i] if proj[i] in top else "OTHER") for i in tr}
        I_y = mi_with_label(V, {i: y[i] for i in tr}, tr)
        I_p = mi_with_label(V, plab, tr)
        hv = H(Counter(np.concatenate([V[i].numpy() for i in tr]).tolist()))
        hvk = cond_H(V, kind, tr)
        # inner split of training projects into two halves
        gkf = GroupKFold(n_splits=2)
        aucs, lo = [], []
        for a, b in gkf.split(tr, y[tr], proj[tr]):
            A, B = tr[a], tr[b]
            Xa, Xb = bag(V, A, nfeat), bag(V, B, nfeat)
            clf = LogisticRegression(C=0.5, max_iter=2000, class_weight="balanced")
            clf.fit(Xa, y[A])
            aucs.append(roc_auc_score(y[B], clf.decision_function(Xb)))
            # per-symbol smoothed log-odds of vulnerability in this half
            pos = np.zeros(nfeat); tot = np.zeros(nfeat)
            for i in A:
                u = np.unique(V[i].numpy()); tot[u] += 1; pos[u] += y[i]
            base = y[A].mean()
            lo.append((np.log((pos + base) / (tot - pos + 1 - base)), tot))
        (l1, t1), (l2, t2) = lo
        m = (t1 >= 5) & (t2 >= 5); w = np.minimum(t1, t2)[m]
        if m.sum() > 2:
            x1, x2 = l1[m], l2[m]
            c = np.cov(x1, x2, aweights=w); stab = float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1] + 1e-12))
        else:
            stab = float("nan")
        r = dict(view=view, fold=fo, alphabet=nfeat, oov=oov, H=hv, H_given_kind=hvk,
                 I_y=I_y, I_p=I_p, ratio=I_y / max(I_p, 1e-9), stab=stab,
                 proxy_auc=float(np.mean(aucs)))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
        out.append(r)
json.dump(out, open(f"experiments/pilot/{corpus}_metrics.json", "w"), indent=1)
