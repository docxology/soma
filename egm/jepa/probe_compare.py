#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare generative outcome-latent JEPA vs. discriminative & ranking probes.

Addresses issue #83 (J3K420) and tests two concrete hypotheses against both:
  1. Real saved vectors in ``docs/macq/jepa-first/{struct-run,evals-run}/``
  2. Controlled synthetic power-curve benchmarks (``N = 32..512`` tasks) where
     a low-dimensional pass/fail boundary is buried inside high-variance
     surface-syntax variation (the exact failure mode of affine outcome-latent
     prediction on discrete code/structured text).

Methods compared under strict group-by-task k-fold CV (zero task leakage):
  jepa_gen          baseline fit.py: PCA(rank) -> outcome latent ridge -> readout
  probe_ols         baseline fit.py: PCA(rank) -> ridge straight onto y
  probe_no_before   ablation dropping identical-per-task `before` nuisance dims
  probe_centered    within-task centered ridge on (action, patched) deltas
  probe_logreg_l2   discriminative L2 logistic regression with wide lambda CV
  probe_rank_margin pairwise within-task logistic ranking (x_pos - x_neg)
  logprob           model's own mean token log-probability
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from fit import (
    STATES,
    group_folds,
    load,
    pca_fit,
    ridge,
    sign_test,
)

WIDE_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _ridge_cv_grid(
    x: np.ndarray,
    y: np.ndarray,
    groups: list[str],
    seed: int,
    lambdas: tuple[float, ...] = WIDE_LAMBDAS,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Shared ridge CV helper using identical regularization grid across all methods."""
    folds = group_folds(groups, 3, seed)
    best = (math.inf, lambdas[0])
    for lam in lambdas:
        err = 0.0
        valid = 0
        for f in range(3):
            tr, te = folds != f, folds == f
            if tr.sum() < 2 or te.sum() == 0:
                continue
            w, b = ridge(x[tr], y[tr], lam)
            err += float(((x[te] @ w + b - y[te]) ** 2).sum())
            valid += 1
        if valid == 0:
            err = math.inf
        best = min(best, (err, lam))
    return (*ridge(x, y, best[1]), best[1])


def _fit_logreg_l2(x: np.ndarray, y: np.ndarray, lam: float, steps: int = 80) -> tuple[np.ndarray, float]:
    """Convex L2-regularized binary logistic regression via damped Newton + Armijo line search."""
    n, d = x.shape
    reg = lam * n
    xb = np.hstack([x, np.ones((n, 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg_mat = np.eye(d + 1, dtype=np.float64) * reg
    reg_mat[-1, -1] = 1e-6

    def _obj(th: np.ndarray) -> float:
        logits = np.clip(xb @ th, -30.0, 30.0)
        nll = float(np.sum(np.logaddexp(0.0, logits) - y * logits))
        return nll + 0.5 * float(th @ (reg_mat @ th))

    cur = _obj(theta)
    for _ in range(steps):
        logits = xb @ theta
        p = _sigmoid(logits)
        g = xb.T @ (p - y) + reg_mat @ theta
        wt = np.maximum(p * (1.0 - p), 1e-6)
        h = (xb * wt[:, None]).T @ xb + reg_mat
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            step, *_ = np.linalg.lstsq(h, g, rcond=None)
        alpha = 1.0
        improved = False
        g_dot_step = float(g @ step)
        while alpha >= 1e-4:
            cand = theta - alpha * step
            cand_obj = _obj(cand)
            if cand_obj <= cur - 1e-4 * alpha * max(g_dot_step, 0.0):
                theta = cand
                cur = cand_obj
                improved = True
                break
            alpha *= 0.5
        if not improved or float(np.max(np.abs(alpha * step))) < 1e-6:
            break
    return theta[:-1], float(theta[-1])


def _fit_logreg_cv(x: np.ndarray, y: np.ndarray, groups: list[str], seed: int) -> tuple[np.ndarray, float, float]:
    folds = group_folds(groups, 3, seed)
    best = (math.inf, WIDE_LAMBDAS[0])
    for lam in WIDE_LAMBDAS:
        loss = 0.0
        valid = 0
        for f in range(3):
            tr, te = folds != f, folds == f
            if tr.sum() < 4 or te.sum() == 0 or y[tr].min() == y[tr].max():
                continue
            w, b = _fit_logreg_l2(x[tr], y[tr], lam)
            p = np.clip(_sigmoid(x[te] @ w + b), 1e-7, 1.0 - 1e-7)
            loss += float(-(y[te] * np.log(p) + (1.0 - y[te]) * np.log(1.0 - p)).sum())
            valid += 1
        if valid == 0:
            loss = math.inf
        best = min(best, (loss, lam))
    w, b = _fit_logreg_l2(x, y, best[1])
    return w, b, best[1]


def _task_center(x: np.ndarray, tasks: np.ndarray) -> np.ndarray:
    """Subtract per-task mean vector. Precondition: Best-of-k tasks with k >= 2 (k=1 collapses to 0)."""
    out = np.empty_like(x)
    for t in np.unique(tasks):
        mask = tasks == t
        out[mask] = x[mask] - x[mask].mean(axis=0, keepdims=True)
    return out


def _pairwise_diffs(x: np.ndarray, y: np.ndarray, tasks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build antisymmetric (x_pos - x_neg, +1) and (x_neg - x_pos, 0) pairs per task."""
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for t in np.unique(tasks):
        idx = np.flatnonzero(tasks == t)
        pos = idx[y[idx] == 1]
        neg = idx[y[idx] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        for i in pos:
            for j in neg:
                d = x[i] - x[j]
                xs.append(d)
                ys.append(1.0)
                xs.append(-d)
                ys.append(0.0)
    if not xs:
        return np.zeros((0, x.shape[1]), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.vstack(xs), np.asarray(ys, dtype=np.float64)


def _fit_pairwise_rank_cv(
    x: np.ndarray, y: np.ndarray, tasks: np.ndarray, seed: int
) -> tuple[np.ndarray, float]:
    folds = group_folds(list(tasks), 3, seed)
    best = (math.inf, WIDE_LAMBDAS[0])
    for lam in WIDE_LAMBDAS:
        loss = 0.0
        n_pairs_te = 0
        for f in range(3):
            tr, te = folds != f, folds == f
            dtr, ytr = _pairwise_diffs(x[tr], y[tr], tasks[tr])
            dte, yte = _pairwise_diffs(x[te], y[te], tasks[te])
            if len(dtr) < 2 or len(dte) == 0:
                continue
            w, _ = _fit_logreg_l2(dtr, ytr, lam)
            p = np.clip(_sigmoid(dte @ w), 1e-7, 1.0 - 1e-7)
            loss += float(-(yte * np.log(p) + (1.0 - yte) * np.log(1.0 - p)).sum())
            n_pairs_te += len(dte)
        if n_pairs_te == 0:
            loss = math.inf
        best = min(best, (loss, lam))
    dall, yall = _pairwise_diffs(x, y, tasks)
    if len(dall) < 2:
        return np.zeros(x.shape[1], dtype=np.float64), best[1]
    w, _ = _fit_logreg_l2(dall, yall, best[1])
    return w, best[1]


def _within_task_auc(scores: np.ndarray, y: np.ndarray, tasks: np.ndarray, mixed: list[str]) -> float | None:
    good = tot = 0.0
    for t in mixed:
        idx = np.flatnonzero(tasks == t)
        pos, neg = scores[idx][y[idx] == 1], scores[idx][y[idx] == 0]
        d = pos[:, None] - neg[None, :]
        good += float((d > 0).sum() + 0.5 * (d == 0).sum())
        tot += float(d.size)
    return float(good / tot) if tot else None


def evaluate_all(
    rows: list[dict[str, Any]],
    vecs: dict[str, np.ndarray],
    rank: int = 32,
    folds: int = 10,
    seed: int = 0,
    threshold: int = 2,
) -> dict[str, Any]:
    tasks = np.array([r["task"] for r in rows])
    y = (np.array([r["level"] for r in rows], dtype=np.float64) >= threshold).astype(np.float64)
    lp = np.array([r["logprob"] if r["logprob"] is not None else -math.inf for r in rows], dtype=np.float64)
    names = sorted(set(tasks.tolist()))
    mixed = [t for t in names if 0 < y[tasks == t].sum() < (tasks == t).sum()]

    k_folds = min(folds, len(names))
    fold = group_folds(list(tasks), k_folds, seed)
    methods = (
        "jepa_gen",
        "probe_ols",
        "probe_no_before",
        "probe_centered",
        "probe_logreg_l2",
        "probe_rank_margin",
    )
    scores: dict[str, np.ndarray] = {m: np.zeros(len(rows), dtype=np.float64) for m in methods}
    scores["logprob"] = lp
    num = den = 0.0

    for f in range(k_folds):
        tr, te = fold != f, fold == f
        tr_tasks = tasks[tr]
        te_tasks = tasks[te]
        enc = {s: pca_fit(vecs[s][tr], rank) for s in STATES}
        z_tr = {s: (vecs[s][tr] - enc[s][0]) @ enc[s][1] for s in STATES}
        z_te = {s: (vecs[s][te] - enc[s][0]) @ enc[s][1] for s in STATES}

        x_full_tr = np.concatenate([z_tr["before"], z_tr["action"], z_tr["patched"]], axis=1)
        x_full_te = np.concatenate([z_te["before"], z_te["action"], z_te["patched"]], axis=1)
        x_nb_tr = np.concatenate([z_tr["action"], z_tr["patched"]], axis=1)
        x_nb_te = np.concatenate([z_te["action"], z_te["patched"]], axis=1)
        x_ct_tr = _task_center(x_nb_tr, tr_tasks)
        x_ct_te = _task_center(x_nb_te, te_tasks)

        # 1. Baseline JEPA (outcome latent ridge -> readout, shared WIDE_LAMBDAS grid)
        w_p, b_p, _ = _ridge_cv_grid(x_full_tr, z_tr["outcome"], list(tr_tasks), seed)
        w_r, b_r, _ = _ridge_cv_grid(z_tr["outcome"], y[tr, None], list(tr_tasks), seed)
        pred_out = x_full_te @ w_p + b_p
        scores["jepa_gen"][te] = (pred_out @ w_r + b_r)[:, 0]
        num += float(((z_te["outcome"] - pred_out) ** 2).sum())
        den += float(((z_te["outcome"] - z_te["outcome"].mean(0)) ** 2).sum())

        # 2. Baseline OLS probe (shared WIDE_LAMBDAS grid)
        wp, bp, _ = _ridge_cv_grid(x_full_tr, y[tr, None], list(tr_tasks), seed)
        scores["probe_ols"][te] = (x_full_te @ wp + bp)[:, 0]

        # 3. Drop identical-per-task `before` vector (shared WIDE_LAMBDAS grid)
        wnb, bnb, _ = _ridge_cv_grid(x_nb_tr, y[tr, None], list(tr_tasks), seed)
        scores["probe_no_before"][te] = (x_nb_te @ wnb + bnb)[:, 0]

        # 4. Within-task centered ridge (shared WIDE_LAMBDAS grid)
        wc, bc, _ = _ridge_cv_grid(x_ct_tr, y[tr, None], list(tr_tasks), seed)
        scores["probe_centered"][te] = (x_ct_te @ wc + bc)[:, 0]

        # 5. Discriminative L2 logistic probe on task-centered (action, patched)
        wl, bl, _ = _fit_logreg_cv(x_ct_tr, y[tr], list(tr_tasks), seed)
        scores["probe_logreg_l2"][te] = x_ct_te @ wl + bl

        # 6. Pairwise within-task Bradley-Terry logistic ranking
        wr, _ = _fit_pairwise_rank_cv(x_nb_tr, y[tr], tr_tasks, seed)
        scores["probe_rank_margin"][te] = x_nb_te @ wr

    picks: dict[str, dict[str, float]] = {m: {} for m in (*methods, "logprob", "random", "oracle")}
    for t in names:
        idx = np.flatnonzero(tasks == t)
        for m in (*methods, "logprob"):
            j = idx[int(np.argmax(scores[m][idx]))]
            picks[m][t] = float(y[j])
        picks["random"][t] = float(y[idx].mean())
        picks["oracle"][t] = float(y[idx].max())

    arr = {m: np.array([picks[m][t] for t in names]) for m in picks}
    summary: dict[str, Any] = {}
    for m in (*methods, "logprob", "random", "oracle"):
        entry: dict[str, Any] = {
            "accept": float(arr[m].mean()),
            "accept_on_mixed": float(np.mean([picks[m][t] for t in mixed])) if mixed else None,
        }
        if m in (*methods, "logprob"):
            entry["within_task_auc"] = _within_task_auc(scores[m], y, tasks, mixed)
        if m != "random" and m != "oracle":
            w, l, p = sign_test(arr[m], arr["logprob"])
            entry["vs_logprob"] = {"wins": w, "losses": l, "p": p}
        summary[m] = entry

    return {
        "tasks": len(names),
        "rows": len(rows),
        "mixed_tasks": len(mixed),
        "rank": rank,
        "outcome_latent_r2": float(1.0 - num / den) if den > 0 else 0.0,
        "methods": summary,
    }


def make_synthetic_dataset(
    n_tasks: int,
    k: int = 4,
    dim: int = 128,
    signal_dim: int = 4,
    syntax_noise_scale: float = 4.0,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Generate a discrete-code-like dataset where pass/fail lives in a small subspace
    while `outcome` embeddings are dominated by irrelevant surface-syntax variation."""
    rng = np.random.default_rng(seed)
    w_pass = rng.normal(0.0, 1.0, size=signal_dim)
    w_pass /= np.linalg.norm(w_pass)
    # Surface syntax dominates `outcome` variance (10x+ larger than pass/fail direction)
    syntax_proj = rng.normal(0.0, syntax_noise_scale, size=(dim - signal_dim, dim)) / math.sqrt(dim)

    rows: list[dict[str, Any]] = []
    before_l, action_l, patched_l, outcome_l = [], [], [], []
    for t in range(n_tasks):
        b_vec = rng.normal(0.0, 1.0, size=dim)
        # Task-level difficulty shift (orthogonal nuance for within-task picking)
        task_offset = rng.normal(0.0, 1.5, size=dim)
        for c in range(k):
            sig = rng.normal(0.0, 1.0, size=signal_dim)
            nuis = rng.normal(0.0, 1.0, size=dim - signal_dim)
            act = np.concatenate([sig, nuis]) + task_offset
            pat = act + rng.normal(0.0, 0.3, size=dim)
            margin = float(sig @ w_pass)
            passed = int(rng.random() < _sigmoid(2.5 * margin))
            syntax_vec = nuis @ syntax_proj
            # Outcome latent carries huge irrelevant syntax variance + weak pass signal
            out = syntax_vec + rng.normal(0.0, 0.5, size=dim)
            out[:signal_dim] += 0.8 * (2.0 * passed - 1.0) * w_pass
            rows.append(
                {
                    "task": f"syn-{t:04d}",
                    "cand": c,
                    "level": 3 if passed else 1,
                    "logprob": float(rng.normal(0.0, 1.0) + 0.15 * margin),
                }
            )
            before_l.append(b_vec)
            action_l.append(act)
            patched_l.append(pat)
            outcome_l.append(out)
    vecs = {
        "before": np.vstack(before_l),
        "action": np.vstack(action_l),
        "patched": np.vstack(patched_l),
        "outcome": np.vstack(outcome_l),
    }
    return rows, vecs


def format_table(label: str, res: dict[str, Any]) -> str:
    lines = [
        f"### {label}",
        f"tasks={res['tasks']} rows={res['rows']} mixed={res['mixed_tasks']} rank={res['rank']} outcome_R2={res['outcome_latent_r2']:.3f}",
        "",
        "| method | accept | mixed | within-task AUC | vs logprob (w/l, p) |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for m, d in res["methods"].items():
        mix = f"{100 * d['accept_on_mixed']:.1f}%" if d["accept_on_mixed"] is not None else "—"
        auc = f"{d['within_task_auc']:.3f}" if "within_task_auc" in d and d["within_task_auc"] is not None else "—"
        vl = (
            f"{d['vs_logprob']['wins']}/{d['vs_logprob']['losses']} (p={d['vs_logprob']['p']:.4f})"
            if "vs_logprob" in d
            else "—"
        )
        lines.append(f"| `{m}` | {100 * d['accept']:.1f}% | {mix} | {auc} | {vl} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real-dir", action="append", default=[], help="saved collect.py run dir (repeatable)")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--power-curve", action="store_true", help="run N=32..512 synthetic surface-syntax test")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    report: dict[str, Any] = {"real": {}, "synthetic_power_curve": []}
    for d in args.real_dir:
        rows, vecs = load(d)
        res = evaluate_all(rows, vecs, rank=min(args.rank, max(4, len(rows) // 4)))
        key = Path(d).name
        report["real"][key] = res
        print(format_table(f"REAL: {key}", res))
        print()

    if args.power_curve:
        for n_tasks in (32, 64, 128, 256, 512):
            rows, vecs = make_synthetic_dataset(n_tasks=n_tasks, dim=128, signal_dim=4, syntax_noise_scale=4.0, seed=7)
            res = evaluate_all(rows, vecs, rank=32, folds=5, seed=7)
            res["n_tasks"] = n_tasks
            report["synthetic_power_curve"].append(res)
            print(format_table(f"SYNTHETIC surface-syntax trap (N={n_tasks})", res))
            print()

    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
