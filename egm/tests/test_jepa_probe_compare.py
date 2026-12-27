# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit checks for egm/jepa/probe_compare.py (issue #83)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "egm" / "jepa"))

import probe_compare  # noqa: E402


def test_discriminative_probes_beat_generative_jepa_on_syntax_trap():
    rows, vecs = probe_compare.make_synthetic_dataset(
        n_tasks=160,
        k=4,
        dim=64,
        signal_dim=4,
        syntax_noise_scale=4.0,
        seed=11,
    )
    res = probe_compare.evaluate_all(rows, vecs, rank=24, folds=4, seed=11)
    assert res["mixed_tasks"] > 100
    jepa_auc = res["methods"]["jepa_gen"]["within_task_auc"]
    lr_auc = res["methods"]["probe_logreg_l2"]["within_task_auc"]
    rank_auc = res["methods"]["probe_rank_margin"]["within_task_auc"]
    assert lr_auc > jepa_auc + 0.08
    assert rank_auc > jepa_auc + 0.08


def test_logreg_line_search_converges_on_separable_data():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=(80, 6))
    y = (x[:, 0] > 0.0).astype(np.float64)
    w, b = probe_compare._fit_logreg_l2(x, y, lam=1e-2)
    preds = (x @ w + b) > 0.0
    assert float(np.mean(preds == (y == 1.0))) >= 0.95


def test_task_center_single_candidate_is_zero():
    x = np.array([[1.0, 2.0], [3.0, 4.0]])
    tasks = np.array(["t0", "t1"])
    centered = probe_compare._task_center(x, tasks)
    assert np.allclose(centered, 0.0)


def test_shared_ridge_grid_handles_degenerate_folds():
    rng = np.random.default_rng(3)
    x = rng.normal(0.0, 1.0, size=(6, 3))
    y = rng.normal(0.0, 1.0, size=(6, 1))
    groups = ["a", "a", "b", "b", "c", "c"]
    w, b, lam = probe_compare._ridge_cv_grid(x, y, groups, seed=0)
    assert w.shape == (3, 1)
    assert b.shape == (1,)
    assert lam in probe_compare.WIDE_LAMBDAS
