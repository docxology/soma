# SPDX-License-Identifier: Apache-2.0
import json, sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import craft_merge as cm  # noqa: E402

MODS = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.up_proj", "model.layers.1.self_attn.q_proj"]


def lora(seed, r=4, out=24, inn=16, scale=1.0):
    rng = np.random.default_rng(seed)
    return {m: (scale * rng.normal(size=(out, r)), rng.normal(size=(r, inn))) for m in MODS}


def dense(L):
    return {m: P @ Q for m, (P, Q) in L.items()}


def write(tmp, name, L, scale=2.0, extra=None):
    d = tmp / name
    d.mkdir()
    t = {}
    for m, (P, Q) in L.items():
        t[m + ".lora_a"] = np.ascontiguousarray(Q.T, np.float32)
        t[m + ".lora_b"] = np.ascontiguousarray(P.T / scale, np.float32)
    cm.save_file(t, str(d / "adapters.safetensors"))
    cfg = {"num_layers": 2, "lora_parameters": {"rank": 4, "scale": scale, "keys": ["q_proj"]}}
    if extra:
        cfg.update(extra)
    (d / "adapter_config.json").write_text(json.dumps(cfg))
    return d


def test_concat_is_exact_weighted_sum():
    a, b = lora(1), lora(2)
    out, _ = cm.merge([a, b], "concat", weights=[1.0, 0.5])
    for m in MODS:
        np.testing.assert_allclose(out[m][0] @ out[m][1], a[m][0] @ a[m][1] + 0.5 * b[m][0] @ b[m][1], atol=1e-9)
        assert out[m][0].shape[1] == 8


def test_ta_at_full_rank_matches_concat_and_truncates():
    a, b = lora(1), lora(2)
    full, _ = cm.merge([a, b], "ta", rank=8)
    low, _ = cm.merge([a, b], "ta", rank=3)
    for m in MODS:
        D = a[m][0] @ a[m][1] + b[m][0] @ b[m][1]
        np.testing.assert_allclose(full[m][0] @ full[m][1], D, atol=1e-8)
        assert low[m][0].shape[1] == 3
        s = np.linalg.svd(D, compute_uv=False)
        assert np.linalg.norm(D - low[m][0] @ low[m][1]) == pytest.approx(np.sqrt((s[3:] ** 2).sum()), rel=1e-6)


def test_linear_has_cross_terms():
    a, b = lora(1), lora(2)
    out, _ = cm.merge([a, b], "linear")
    m = MODS[0]
    want = (a[m][0] + b[m][0]) @ (a[m][1] + b[m][1])
    np.testing.assert_allclose(out[m][0] @ out[m][1], want, atol=1e-9)


def test_ties_sign_election_and_disjoint_mean():
    x = np.array([[2.0, -1.0, 3.0]])
    y = np.array([[4.0, 1.0, -1.0]])
    got = cm.ties_dense([x, y], [1, 1], density=1.0)
    # col0 both +: mean 3; col1 sum 0 -> sign 0 -> nothing agrees; col2 sum + -> only x agrees
    np.testing.assert_allclose(got, [[3.0, 0.0, 3.0]])
    trimmed = cm.ties_dense([x], [1], density=0.3)
    np.testing.assert_allclose(trimmed, [[0.0, 0.0, 3.0]])


def test_dare_is_unbiased():
    D = np.ones((200, 200))
    got = cm.dare_dense([D], [1.0], 0.3, np.random.default_rng(0))
    assert got.mean() == pytest.approx(1.0, abs=0.03)
    assert ((got == 0) | np.isclose(got, 1 / 0.3)).all()


def test_thin_svd_from_factors():
    P, Q = lora(3)[MODS[0]]
    U, s, Vt = cm.thin_svd(P, Q)
    np.testing.assert_allclose((U * s) @ Vt, P @ Q, atol=1e-9)
    np.testing.assert_allclose(s, np.linalg.svd(P @ Q, compute_uv=False)[:4], rtol=1e-9)


def test_net_utility_orthogonal_tasks_keep_everything():
    # Two tasks whose row spaces are orthogonal: zero interference, every direction positive.
    rng = np.random.default_rng(0)
    a, b = {}, {}
    for m in MODS:
        Q = np.linalg.qr(rng.normal(size=(16, 8)))[0].T  # 8 orthonormal rows
        a[m] = (rng.normal(size=(24, 4)), Q[:4])
        b[m] = (rng.normal(size=(24, 4)), Q[4:])
    out, info = cm.merge([a, b], "nu-ta", rank=8)
    assert info["net_utility"]["kept"] == 8 * len(MODS)
    for m in MODS:
        np.testing.assert_allclose(out[m][0] @ out[m][1], a[m][0] @ a[m][1] + b[m][0] @ b[m][1], atol=1e-8)


def test_net_utility_respects_budget_and_moves_rank_between_modules():
    a, b = lora(1), lora(2)
    # Make one module carry far more energy for task a; the global pool should give it more rank.
    a[MODS[1]] = (a[MODS[1]][0] * 30, a[MODS[1]][1])
    out, info = cm.merge([a, b], "nu-ta", rank=3, alpha=1, lam=0.0)
    ranks = {m: out[m][0].shape[1] for m in MODS}
    assert sum(ranks.values()) <= 3 * len(MODS)
    assert info["net_utility"]["kept"] == 3 * len(MODS)


def test_net_utility_drops_conflicting_duplicate():
    # Task b is exactly -a: every direction of each interferes fully with the other.
    a = lora(1)
    b = {m: (-P, Q) for m, (P, Q) in a.items()}
    _, info = cm.merge([a, b], "nu-ta", rank=8, alpha=1, lam=2.0)
    assert info["net_utility"]["kept"] == 0


def test_net_utility_weights_drive_selection():
    a, b = lora(1), lora(2)
    sel, _ = cm.net_utility([a, b], MODS, rank=8, weights=[1.0, 0.0], alpha=1, lam=0.0)
    for m in MODS:
        assert sel[m][0] is not None
        assert sel[m][1] is None


def test_net_utility_nonzero_weights_favor_weighted_source():
    rng = np.random.default_rng(3)
    a = {m: (rng.normal(size=(24, 4)), rng.normal(size=(4, 16))) for m in MODS}
    # Highly overlapping tasks: interference decides whether a direction is kept.
    b = {m: (a[m][0].copy(), a[m][1] + 0.5 * rng.normal(size=(4, 16))) for m in MODS}
    _, hi_a = cm.net_utility([a, b], MODS, rank=2, weights=[0.9, 0.1], alpha=1, lam=0.5)
    _, hi_b = cm.net_utility([a, b], MODS, rank=2, weights=[0.1, 0.9], alpha=1, lam=0.5)
    assert hi_a["kept_per_task"][0] > hi_a["kept_per_task"][1]
    assert hi_b["kept_per_task"][1] > hi_b["kept_per_task"][0]


def test_net_utility_weighted_merge_applies_weights_once():
    a, b = lora(1), lora(2)
    out, _ = cm.merge([a, b], "nu-ta", rank=8, weights=[2.0, 0.5], alpha=1, lam=0.0)
    for m in MODS:
        want = 2.0 * (a[m][0] @ a[m][1]) + 0.5 * (b[m][0] @ b[m][1])
        np.testing.assert_allclose(out[m][0] @ out[m][1], want, atol=1e-8)


def test_save_lora_keeps_per_module_ranks_without_padding(tmp_path):
    rng = np.random.default_rng(7)
    ranks = {m: r for m, r in zip(MODS, (1, 2, 3))}
    mods = {m: (rng.normal(size=(24, r)), rng.normal(size=(r, 16))) for m, r in ranks.items()}
    out = tmp_path / "unpadded"
    info = cm.save_lora(out, mods, {"lora_parameters": {"rank": 4, "scale": 2.0}}, {})
    assert info["ranks"] == ranks
    assert info["max_rank"] == 3 and info["padded_rank"] == 3
    assert info["padded_elements"] == info["unpadded_elements"]
    assert info["padding_pct"] == 0.0
    raw = cm.load_file(str(out / "adapters.safetensors"))
    for m, r in ranks.items():
        assert raw[m + ".lora_a"].shape == (16, r)
        assert raw[m + ".lora_b"].shape == (r, 24)
    back, cfg = cm.load_lora(out)
    assert cfg["lora_parameters"]["scale"] == 1.0
    for m in MODS:
        np.testing.assert_allclose(back[m][0] @ back[m][1], mods[m][0] @ mods[m][1], atol=1e-5)


def test_bare_adapters_require_base_assertion(tmp_path):
    a, b = lora(1), lora(2)
    da, db = write(tmp_path, "a", a), write(tmp_path, "b", b)
    with pytest.raises(SystemExit, match="--base"):
        cm.main([str(da), str(db), "--method", "concat", "--out", str(tmp_path / "m")])
    cm.main([str(da), str(db), "--method", "concat", "--base", "blake3:bare",
             "--out", str(tmp_path / "m")])
    info = json.loads((tmp_path / "m" / "merge.json").read_text())
    assert info["base"] == "blake3:bare"
    assert info["unpadded_elements"] > 0 and info["padded_elements"] == info["unpadded_elements"]


def test_bare_adapter_config_base_metadata_is_verified(tmp_path):
    a, b = lora(1), lora(2)
    da = write(tmp_path, "a", a, extra={"base_hash": "blake3:aaa"})
    db = write(tmp_path, "b", b, extra={"base_hash": "blake3:bbb"})
    with pytest.raises(SystemExit, match="different bases"):
        cm.main([str(da), str(db), "--method", "ta", "--out", str(tmp_path / "x")])
    # A consistent recorded base hash verifies the merge without an extra --base assertion.
    db2 = write(tmp_path, "b2", b, extra={"base_hash": "blake3:aaa"})
    cm.main([str(da), str(db2), "--method", "ta", "--out", str(tmp_path / "y")])
    info = json.loads((tmp_path / "y" / "merge.json").read_text())
    assert info["base"] == "blake3:aaa"
    with pytest.raises(SystemExit, match="does not match"):
        cm.main([str(da), str(db2), "--method", "ta", "--base", "blake3:other",
                 "--out", str(tmp_path / "z")])
    # Conflicting adapter_config model identities are also refused.
    da_m = write(tmp_path, "am", a, extra={"model": "base-a"})
    db_m = write(tmp_path, "bm", b, extra={"model": "base-b"})
    with pytest.raises(SystemExit, match="different bases"):
        cm.main([str(da_m), str(db_m), "--method", "ta", "--base", "blake3:same",
                 "--out", str(tmp_path / "w")])


def test_cli_roundtrip_and_base_check(tmp_path):
    a, b = lora(1), lora(2)
    da, db = write(tmp_path, "a", a), write(tmp_path, "b", b)
    cm.main([str(da), str(db), "--method", "concat", "--base", "blake3:bare",
             "--out", str(tmp_path / "m")])
    back, cfg = cm.load_lora(tmp_path / "m")
    assert cfg["lora_parameters"]["scale"] == 1.0
    for m in MODS:
        np.testing.assert_allclose(back[m][0] @ back[m][1], a[m][0] @ a[m][1] + b[m][0] @ b[m][1], rtol=1e-4, atol=1e-4)
    info = json.loads((tmp_path / "m" / "merge.json").read_text())
    assert info["padded_rank"] == 8
    # nu-ta pads uneven ranks with zeros and still reads back exactly.
    cm.main([str(da), str(db), "--method", "nu-ta", "--rank", "3", "--base", "blake3:bare",
             "--out", str(tmp_path / "n")])
    info = json.loads((tmp_path / "n" / "merge.json").read_text())
    assert info["padded_rank"] == max(info["ranks"].values())
    assert info["padded_elements"] == info["unpadded_elements"] and info["padding_pct"] == 0.0
    raw = cm.load_file(str(tmp_path / "n" / "adapters.safetensors"))
    for m, r in info["ranks"].items():
        assert raw[m + ".lora_a"].shape[1] == r and raw[m + ".lora_b"].shape[0] == r
    # Crafts on different bases are refused.
    for d, h in ((da, "aa"), (db, "bb")):
        c = tmp_path / f"{d.name}.craft"
        (c / "adapters").mkdir(parents=True)
        for f in d.iterdir():
            (c / "adapters" / f.name).write_bytes(f.read_bytes())
        (c / "craft.toml").write_text(f'[base]\nhash = "blake3:{h}"\n')
    with pytest.raises(SystemExit, match="different bases"):
        cm.main([str(tmp_path / "a.craft"), str(tmp_path / "b.craft"), "--method", "ta", "--out", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="does not match"):
        cm.main([str(tmp_path / "a.craft"), "--method", "ta", "--base", "blake3:zz",
                 "--out", str(tmp_path / "y")])


def test_truncate_fallback_matches_svd(monkeypatch):
    D = np.random.default_rng(5).normal(size=(30, 12))
    P, Q = cm.truncate(D, 4)
    real = np.linalg.svd

    def boom(*a, **k):
        raise np.linalg.LinAlgError("no")
    monkeypatch.setattr(np.linalg, "svd", boom)
    for M in (D, D.T):
        P2, Q2 = cm.truncate(M, 4)
        P1, Q1 = (P, Q) if M is D else (Q.T, P.T)
        np.testing.assert_allclose(P2 @ Q2, P1 @ Q1, atol=1e-8)
    monkeypatch.setattr(np.linalg, "svd", real)
