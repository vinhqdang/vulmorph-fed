import json, glob, sys
import numpy as np
from scipy.stats import spearmanr, pearsonr
corpus = sys.argv[1] if len(sys.argv) > 1 else "bigvul"
runs = [json.load(open(f)) for f in glob.glob(f"experiments/pilot/runs/{corpus}_*.json")]
M = json.load(open(f"experiments/pilot/{corpus}_metrics.json"))
views = sorted({r["view"] for r in runs})
auc = {v: np.mean([r["auc"] for r in runs if r["view"] == v]) for v in views}
sd = {v: np.std([r["auc"] for r in runs if r["view"] == v]) for v in views}
keys = ["proxy_auc", "stab", "ratio", "oov", "alphabet", "H", "H_given_kind", "I_y", "I_p"]
met = {v: {k: np.mean([m[k] for m in M if m["view"] == v]) for k in keys} for v in views}
print(f"{'view':12s} {'GNN AUC':>8s} {'sd':>5s} " + " ".join(f"{k:>9s}" for k in keys))
for v in sorted(views, key=lambda v: -auc[v]):
    print(f"{v:12s} {auc[v]:8.3f} {sd[v]:5.3f} " + " ".join(f"{met[v][k]:9.4f}" for k in keys))
y = [auc[v] for v in views]
print("\nSpearman / Pearson across views (n=%d):" % len(views))
res = {}
for k in keys:
    x = [met[v][k] for v in views]
    rs, ps = spearmanr(x, y); rp, pp = pearsonr(x, y)
    res[k] = dict(spearman=rs, p_s=ps, pearson=rp, p_p=pp)
    print(f"  {k:12s} rho={rs:+.3f} (p={ps:.3f})  r={rp:+.3f} (p={pp:.3f})")
# per-fold: does proxy rank views within a fold?
per = []
for fo in range(5):
    xs = [next(m["proxy_auc"] for m in M if m["view"] == v and m["fold"] == fo) for v in views]
    ys = [next(r["auc"] for r in runs if r["view"] == v and r["fold"] == fo) for v in views]
    per.append(spearmanr(xs, ys)[0])
print("within-fold Spearman(proxy, GNN):", np.round(per, 3), "mean", round(float(np.mean(per)), 3))
json.dump({"auc": auc, "metrics": met, "correlations": res, "within_fold_proxy": per},
          open(f"experiments/pilot/{corpus}_pilot_summary.json", "w"), indent=1, default=float)
