"""
Cross-project evaluation protocol.

Two components:
  * `project_group_kfold` - repeated GroupKFold at project granularity with
    iterative train-only isolation of mega-projects and size-stratified
    block-randomised assignment so every repeat produces genuinely distinct
    project folds while keeping fold sizes balanced and capping single-project
    test dominance.
  * `cluster_bootstrap_ci` - bootstrap confidence intervals resampling whole
    held-out *projects* with replacement, preserving intra-repository
    dependence when testing paired differences between representations.
"""

import random
from typing import Callable, Dict, List, Sequence

import numpy as np


def project_group_kfold(data_list, n_splits: int = 5, n_repeats: int = 2,
                        max_project_share: float = 0.30,
                        seed: int = 0):
    """
    Yield (train_idx, test_idx, info) for repeated project-level GroupKFold.

    1. Mega-project isolation: any repository exceeding `max_project_share` of
       the average testable fold is iteratively moved to the train-only pool
       until no remaining testable repository can dominate a test fold.
    2. Stratified block randomisation: per repeat `rep`, testable repositories
       are ordered by size (ties broken randomly) and grouped into blocks of
       `n_splits`. Each block is assigned across the `n_splits` folds via a
       randomised balance rule so that repeats form distinct repository
       combinations without splitting any repository across train and test.
    """
    projects: Dict[str, List[int]] = {}
    for i, d in enumerate(data_list):
        projects.setdefault(getattr(d, "project", "unknown"), []).append(i)

    names = sorted(projects)
    testable = names[:]
    mega: List[str] = []
    while testable:
        rem_total = sum(len(projects[p]) for p in testable)
        avg_fold = rem_total / max(1, n_splits)
        over = [p for p in testable
                if len(projects[p]) > max_project_share * avg_fold]
        if not over or len(testable) - len(over) < n_splits:
            break
        mega.extend(over)
        over_set = set(over)
        testable = [p for p in testable if p not in over_set]

    for rep in range(n_repeats):
        rng = random.Random(seed + 104729 * (rep + 1))
        ordered = sorted(testable, key=lambda p: (-len(projects[p]), rng.random()))
        folds: List[List[str]] = [[] for _ in range(n_splits)]
        sizes = [0] * n_splits

        for b_start in range(0, len(ordered), n_splits):
            block = ordered[b_start:b_start + n_splits]
            rng.shuffle(block)
            perm = list(range(n_splits))
            rng.shuffle(perm)
            # Assign block repositories to folds prioritizing smaller folds
            # with randomised tie/near-tie breaking.
            fold_order = sorted(range(n_splits),
                                key=lambda k: (sizes[k] // 25, perm[k]))
            for p, fk in zip(block, fold_order):
                folds[fk].append(p)
                sizes[fk] += len(projects[p])

        for f in range(n_splits):
            test_projects = sorted(folds[f])
            if not test_projects:
                continue
            tset = set(test_projects)
            test_idx = [i for p in test_projects for i in projects[p]]
            train_idx = [i for p in names if p not in tset for i in projects[p]]
            if not test_idx or not train_idx:
                continue
            largest = max(len(projects[p]) for p in test_projects)
            info = {
                "repeat": rep,
                "fold": f,
                "n_test": len(test_idx),
                "n_train": len(train_idx),
                "test_fraction": len(test_idx) / len(data_list),
                "n_test_projects": len(test_projects),
                "largest_test_project_share": largest / len(test_idx),
                "excluded_projects": sorted(mega),
                "test_projects": test_projects,
            }
            yield train_idx, test_idx, info


def _build_pos_blocks(y: np.ndarray, s: np.ndarray, g_inv: np.ndarray,
                      n_clusters: int, descending: bool = False):
    """Pre-aggregate cluster counts at positive tie-blocks for exact O(B*C*P) bootstrap."""
    key = -s if descending else s
    order = np.argsort(key, kind="mergesort")
    k_ord, y_ord, g_ord = key[order], y[order], g_inv[order]
    starts = np.r_[0, np.flatnonzero(np.diff(k_ord) != 0) + 1]
    n_blocks = len(starts)
    counts = np.diff(np.r_[starts, len(k_ord)])
    block_id = np.repeat(np.arange(n_blocks), counts)

    pos_mask_blocks = np.zeros(n_blocks, dtype=bool)
    pos_mask_blocks[block_id[y_ord == 1]] = True
    pos_blocks = np.flatnonzero(pos_mask_blocks)
    n_pb = len(pos_blocks)

    next_pb = np.searchsorted(pos_blocks, block_id, side="left")
    valid_elem = next_pb < n_pb

    pb_of_pos = np.searchsorted(pos_blocks, block_id[y_ord == 1])
    p_ck = np.zeros((n_clusters, n_pb), dtype=np.float64)
    np.add.at(p_ck, (g_ord[y_ord == 1], pb_of_pos), 1.0)

    neg_in_pb = (y_ord == 0) & pos_mask_blocks[block_id]
    n_tie_ck = np.zeros((n_clusters, n_pb), dtype=np.float64)
    np.add.at(n_tie_ck, (g_ord[neg_in_pb],
                         np.searchsorted(pos_blocks, block_id[neg_in_pb])), 1.0)

    n_tot_c = np.bincount(g_ord[y_ord == 0], minlength=n_clusters).astype(np.float64)
    p_tot_c = np.bincount(g_ord[y_ord == 1], minlength=n_clusters).astype(np.float64)

    d_tot_ck = np.zeros((n_clusters, n_pb), dtype=np.float64)
    np.add.at(d_tot_ck, (g_ord[valid_elem], next_pb[valid_elem]), 1.0)
    d_neg_ck = np.zeros((n_clusters, n_pb), dtype=np.float64)
    neg_valid = (y_ord == 0) & valid_elem
    np.add.at(d_neg_ck, (g_ord[neg_valid], next_pb[neg_valid]), 1.0)
    return p_ck, n_tie_ck, d_neg_ck, d_tot_ck, p_tot_c, n_tot_c


def _eval_batch_auc(w: np.ndarray, blk):
    p_ck, n_tie_ck, d_neg_ck, _, p_tot_c, n_tot_c = blk
    p = w @ p_ck
    n_tie = w @ n_tie_ck
    cum_n_before = np.cumsum(w @ d_neg_ck, axis=1) - n_tie
    tot_p = w @ p_tot_c
    tot_n = w @ n_tot_c
    valid = (tot_p > 0) & (tot_n > 0)
    out = np.full(len(w), 0.5)
    out[valid] = ((p * (cum_n_before + 0.5 * n_tie)).sum(axis=1)[valid]
                  / (tot_p[valid] * tot_n[valid]))
    return out, valid


def _eval_batch_ap(w: np.ndarray, blk):
    p_ck, _, _, d_tot_ck, p_tot_c, n_tot_c = blk
    p = w @ p_ck
    cum_tp = np.cumsum(p, axis=1)
    cum_t = np.cumsum(w @ d_tot_ck, axis=1)
    tot_p = w @ p_tot_c
    tot_n = w @ n_tot_c
    valid = (tot_p > 0) & (tot_n > 0)
    prec = np.divide(cum_tp, cum_t, out=np.zeros_like(cum_tp), where=(p > 0))
    out = np.zeros(len(w))
    out[valid] = (p * prec).sum(axis=1)[valid] / tot_p[valid]
    return out, valid


def cluster_bootstrap_ci(y_true: Sequence[float], score_a: Sequence[float],
                         score_b: Sequence[float], groups: Sequence[str],
                         metric: Callable[[np.ndarray, np.ndarray], float],
                         n_boot: int = 2000, alpha: float = 0.05,
                         seed: int = 0, _cache: dict = None) -> Dict[str, float]:
    """
    Percentile bootstrap CI for metric(A) - metric(B), resampling whole
    held-out projects with replacement.
    """
    y_true = np.asarray(y_true)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    groups = np.asarray(groups)

    m_name = getattr(metric, "__name__", "")
    is_auc = m_name in ("fast_roc_auc", "_auc", "roc_auc_score")
    is_ap = m_name in ("fast_average_precision", "_ap", "average_precision_score")

    if (is_auc or is_ap) and len(np.unique(y_true)) >= 2:
        if _cache is not None and "uniq" in _cache:
            uniq = _cache["uniq"]
            n_c = _cache["n_c"]
            blk_a = _cache["blk_a"]
            blk_b = _cache["blk_b"]
            observed = _cache["observed"]
        else:
            uniq, g_inv = np.unique(groups, return_inverse=True)
            n_c = len(uniq)
            blk_a = _build_pos_blocks(y_true, score_a, g_inv, n_c, descending=is_ap)
            blk_b = _build_pos_blocks(y_true, score_b, g_inv, n_c, descending=is_ap)
            observed = float(metric(y_true, score_a) - metric(y_true, score_b))
            if _cache is not None:
                _cache.update(uniq=uniq, n_c=n_c, blk_a=blk_a, blk_b=blk_b,
                              observed=observed)

        rng = np.random.default_rng(seed)
        draws = np.array([rng.choice(n_c, size=n_c, replace=True)
                          for _ in range(n_boot)])
        w = np.zeros((n_boot, n_c), dtype=np.float64)
        np.add.at(w, (np.repeat(np.arange(n_boot), n_c), draws.ravel()), 1.0)

        eval_fn = _eval_batch_auc if is_auc else _eval_batch_ap
        va, valid = eval_fn(w, blk_a)
        vb, _ = eval_fn(w, blk_b)
        diffs = (va - vb)[valid]
    else:
        uniq = np.unique(groups)
        idx_by_group = {g: np.where(groups == g)[0] for g in uniq}
        rng = np.random.default_rng(seed)
        observed = metric(y_true, score_a) - metric(y_true, score_b)
        diffs = []
        for _ in range(n_boot):
            picked = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in picked])
            yt = y_true[idx]
            if len(np.unique(yt)) < 2:
                continue
            diffs.append(metric(yt, score_a[idx]) - metric(yt, score_b[idx]))
        diffs = np.asarray(diffs)

    if len(diffs) == 0:
        return {"diff": float(observed), "lo": float("nan"),
                "hi": float("nan"), "p_two_sided": 1.0, "n_clusters": int(len(uniq))}

    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "diff": float(observed),
        "lo": float(lo),
        "hi": float(hi),
        "p_two_sided": float(min(1.0, p)),
        "n_clusters": int(len(uniq)),
        "n_boot": int(len(diffs)),
    }


def trivial_all_positive(y_true: Sequence[float]) -> Dict[str, float]:
    """Metrics of the constant 'everything is vulnerable' floor classifier."""
    y = np.asarray(y_true)
    prev = float(y.mean()) if y.size else 0.0
    f1 = 2 * prev / (1 + prev) if prev > 0 else 0.0
    return {"precision": prev, "recall": 1.0, "f1": f1, "auc": 0.5}


def fast_roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Bit-exact Mann-Whitney / tie-aware ROC-AUC without sklearn validation overhead."""
    import scipy.stats
    pos = (y == 1)
    n_pos = int(pos.sum())
    n_neg = y.size - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    r = scipy.stats.rankdata(s)
    return float((r[pos].sum() - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg))


def fast_average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Bit-exact tie-aware Average Precision without sklearn validation overhead."""
    n_pos = float((y == 1).sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    s_ord = s[order]
    y_ord = y[order]
    distinct = np.flatnonzero(np.r_[np.diff(s_ord) != 0, True])
    tps = np.cumsum(y_ord)[distinct]
    prec = tps / (1.0 + distinct)
    rec = tps / n_pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))
