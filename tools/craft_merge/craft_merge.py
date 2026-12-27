#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Merge several LoRA crafts on one base into one craft.

Inputs are mlx-lm adapter directories (adapters.safetensors + adapter_config.json) or craft
directories holding one under adapters/. Every source must be trained on the same base: with --craft
inputs the craft.toml base hashes are compared and a mismatch is refused (contract rule 1).

Methods (all data-free: no task data or forward pass is used):

  concat    exact task arithmetic: sum of weighted updates, factors stacked (rank = sum of ranks)
  linear    average the A and B factors separately (PEFT "linear"); cheap, inexact, kept as a
            known-weak baseline
  ta        task arithmetic summed densely, then truncated to rank --rank per module (uniform budget)
  ties      TIES (Yadav et al. 2023): trim to top --density per task, elect sign, disjoint mean,
            then truncate to --rank per module
  dare      DARE (Yu et al. 2024): drop with prob 1 - --density, rescale, sum, truncate to --rank
  nu-ta, nu-ties, nu-dare
            Net Utility rank allocation (arXiv 2609.22237): SVD every source update, score each
            singular direction by its own-task benefit minus interference with other tasks'
            row spaces, keep the top --rank x (modules) positive directions over all modules and
            tasks, then merge the kept parts with TA / TIES / DARE. Per-module rank varies and
            --weights scale the source updates inside the utility scoring.

  python craft_merge.py --method nu-ta --rank 16 --out merged/ a.craft b.craft c.craft
  python craft_merge.py --method concat --weights 1,1,0.5 --out merged/ a/ b/ c/ --base blake3:…

Bare adapter directories (no craft.toml) carry no base hash: they require --base <hash/identity> or
an explicit base/base_hash in adapter_config.json, and conflicting adapter bases are refused; craft
inputs compare their craft.toml base hashes and reject mismatches. The output is an mlx-lm adapter
directory with scale 1.0 (scales folded into the factors) and each module stored at its own kept
rank with no zero padding; adapter_config.json's single rank is the maximum rank for metadata, and
merge.json records the exact per-module ranks (ranks), max_rank, element counts and base. Loaders
that read tensor shapes (Fnords, craft_merge) apply each module's exact rank. Needs numpy and
safetensors only.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

METHODS = ["concat", "linear", "ta", "ties", "dare", "nu-ta", "nu-ties", "nu-dare"]


# ---------------------------------------------------------------- I/O

def adapter_dir(p):
    p = Path(p)
    if (p / "adapters" / "adapter_config.json").is_file():
        return p / "adapters"
    if (p / "adapter_config.json").is_file():
        return p
    raise SystemExit(f"{p}: no adapter_config.json (or adapters/adapter_config.json)")


def craft_base(p):
    """The base table of a craft directory's craft.toml, or None for a bare adapter directory."""
    f = Path(p) / "craft.toml"
    if not f.is_file():
        return None
    try:
        import tomllib
    except ImportError:  # Python < 3.11
        import tomli as tomllib
    return tomllib.loads(f.read_text()).get("base")


def adapter_base_meta(p):
    """Optional base identity recorded in an adapter_config.json, or None.

    Bare adapter directories carry no craft.toml base table. Some producers still record the base
    in adapter_config.json (``base_hash``, ``base``, ``base_model`` or ``model``); use it to detect
    conflicting sources instead of letting a bare directory bypass base verification entirely.
    """
    try:
        cfg = json.loads((adapter_dir(p) / "adapter_config.json").read_text())
    except (OSError, SystemExit, ValueError):
        return None

    def parse(value):
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return None
            if value.startswith(("blake3:", "sha256:")):
                return {"hash": value}
            return {"identity": value}
        if isinstance(value, dict):
            h = value.get("hash") or value.get("base_hash")
            if isinstance(h, str) and h.strip():
                return {"hash": h.strip()}
            for key in ("model_id", "model", "id"):
                v = value.get(key)
                if isinstance(v, str) and v.strip():
                    return {"identity": v.strip()}
        return None

    for key in ("base_hash", "base"):
        meta = parse(cfg.get(key))
        if meta:
            return meta
    for key in ("base_model", "model"):
        meta = parse(cfg.get(key))
        if meta:
            return meta
    return None


def load_lora(p):
    """{module: (P, Q)} with delta = P @ Q, P: out x r (scale folded in), Q: r x in. float64."""
    d = adapter_dir(p)
    cfg = json.loads((d / "adapter_config.json").read_text())
    lp = cfg.get("lora_parameters", {})
    scale = float(lp.get("scale", 20.0))  # mlx-lm's default
    t = load_file(str(d / "adapters.safetensors"))
    out = {}
    for k in sorted(t):
        if k.endswith(".lora_a"):
            m = k[: -len(".lora_a")]
            a = t[k].astype(np.float64)            # in x r
            b = t[m + ".lora_b"].astype(np.float64)  # r x out
            out[m] = (scale * b.T, a.T)
    if not out:
        raise SystemExit(f"{d}: no lora_a/lora_b tensors")
    return out, cfg


def save_lora(out, mods, cfg_like, info):
    """mods: {module: (P, Q)}; writes mlx-lm adapters with scale 1 at each module's kept rank.

    No zero padding: every module's lora_a/lora_b tensors are stored at their own rank (tensor
    shapes carry the per-module ranks), and zero-rank modules are omitted. ``padded_rank`` is kept
    as an alias for the maximum rank (the single lora_parameters.rank metadata value) and
    ``padded_elements`` equals ``unpadded_elements`` because nothing is padded.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tensors, ranks = {}, {}
    unpadded_elements = 0
    for m, (P, Q) in sorted(mods.items()):
        r = P.shape[1]
        ranks[m] = r
        unpadded_elements += r * (P.shape[0] + Q.shape[1])
        if r <= 0:
            continue
        tensors[m + ".lora_a"] = np.ascontiguousarray(Q.T, np.float32)
        tensors[m + ".lora_b"] = np.ascontiguousarray(P.T, np.float32)
    save_file(tensors, str(out / "adapters.safetensors"))
    rmax = max(ranks.values()) if ranks else 0
    lp = dict(cfg_like.get("lora_parameters", {}))
    lp.update(rank=max(1, rmax), scale=1.0, dropout=0.0)
    cfg = {k: v for k, v in cfg_like.items() if k != "lora_parameters"}
    cfg["lora_parameters"] = lp
    (out / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    info = dict(info, ranks=ranks, max_rank=rmax, padded_rank=rmax,
                mean_rank=round(sum(ranks.values()) / len(ranks), 2) if ranks else 0.0,
                unpadded_elements=unpadded_elements, padded_elements=unpadded_elements,
                padding_pct=0.0)
    (out / "merge.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


# ---------------------------------------------------------------- linear algebra

def thin_svd(P, Q):
    """SVD of P @ Q from the factors: (U, s, Vt) with only nonzero directions. O(r^2 (in+out))."""
    qp, rp = np.linalg.qr(P)
    qq, rq = np.linalg.qr(Q.T)
    u, s, vt = np.linalg.svd(rp @ rq.T)
    keep = s > s[0] * 1e-9 if s.size and s[0] > 0 else np.zeros_like(s, bool)
    return qp @ u[:, keep], s[keep], (qq @ vt.T[:, keep]).T


def truncate(D, rank):
    """Best rank-`rank` factors (P, Q) of a dense matrix."""
    if rank <= 0:
        return np.zeros((D.shape[0], 0)), np.zeros((0, D.shape[1]))
    try:
        u, s, vt = np.linalg.svd(D, full_matrices=False)
    except np.linalg.LinAlgError:
        # LAPACK's divide-and-conquer SVD can fail to converge on some matrices; the top
        # directions from the smaller Gram matrix are enough for a truncation.
        if D.shape[0] >= D.shape[1]:
            ev, V = np.linalg.eigh(D.T @ D)
            o = np.argsort(-ev)
            s = np.sqrt(np.clip(ev[o], 0, None)); vt = V[:, o].T
            u = (D @ vt.T) / np.where(s > 0, s, 1)
        else:
            ev, U = np.linalg.eigh(D @ D.T)
            o = np.argsort(-ev)
            s = np.sqrt(np.clip(ev[o], 0, None)); u = U[:, o]
            vt = (u.T @ D) / np.where(s > 0, s, 1)[:, None]
    r = min(rank, int((s > (s[0] * 1e-9 if s.size else 0)).sum()))
    return u[:, :r] * s[:r], vt[:r]


def ties_dense(deltas, weights, density):
    """TIES on dense updates: trim each to its top-|density| magnitudes, elect sign, disjoint mean."""
    trimmed = []
    for D, w in zip(deltas, weights):
        D = w * D
        k = int(math.ceil(density * D.size))
        if k < D.size:
            thr = np.partition(np.abs(D).ravel(), D.size - k)[D.size - k]
            D = np.where(np.abs(D) >= thr, D, 0.0)
        trimmed.append(D)
    T = np.stack(trimmed)
    sign = np.sign(T.sum(0))
    agree = (np.sign(T) == sign) & (T != 0)
    num = np.where(agree, T, 0.0).sum(0)
    cnt = agree.sum(0)
    return np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0)


def dare_dense(deltas, weights, density, rng):
    """DARE: drop each entry with prob 1 - density, rescale the survivors by 1/density, then sum."""
    out = np.zeros_like(deltas[0])
    for D, w in zip(deltas, weights):
        mask = rng.random(D.shape) < density
        out += w * np.where(mask, D / density, 0.0)
    return out


# ---------------------------------------------------------------- Net Utility (arXiv 2609.22237)

def _weights_or_default(weights, n):
    if weights is None:
        return [1.0] * n
    weights = [float(w) for w in weights]
    if len(weights) != n:
        raise ValueError(f"weights needs one value per source ({n}); got {len(weights)}")
    return weights


def heterogeneity(loras, weights=None):
    """h = Var_i log ||dW_i||_F^2 over tasks (paper eq. 10); alpha = 0 when tasks differ a lot."""
    weights = _weights_or_default(weights, len(loras))
    e = []
    for L, weight in zip(loras, weights):
        tot = 0.0
        for P, Q in L.values():
            _, s, _ = thin_svd(P, Q)
            tot += float(((weight * s) ** 2).sum())
        e.append(math.log(max(tot, 1e-30)))
    return float(np.var(e))


def net_utility(loras, modules, rank, alpha=None, lam=None, weights=None):
    """Select singular directions. Returns (selection, info) where selection[m][i] = (U, s, Vt) kept.

    ``weights`` scale each source update (w_i * dW_i) inside the utility score, so a source with
    weight zero contributes neither benefit nor interference. Returned components stay unscaled;
    merge() applies each weight exactly once when building the output factors.
    """
    n = len(loras)
    weights = _weights_or_default(weights, n)
    if alpha is None:
        h = heterogeneity(loras, weights)
        alpha = 0 if h > 1.0 else 1
    else:
        h = None
    comps = {}  # m -> list over tasks of (U, s, Vt)
    benefit, inter, idx = [], [], []
    p = 2 + 2 * alpha
    for m in modules:
        svds = [thin_svd(*L[m]) if m in L else (None, np.zeros(0), None) for L in loras]
        comps[m] = svds
        # Keep each task's normalization from its unweighted singular values, then scale its
        # update by ``weights[j]`` in its own benefit and interference terms. Higher weights
        # therefore make a source's directions more valuable, while a zero weight removes it.
        w0 = [float((s ** p).sum()) for (_, s, _) in svds]
        for j, (_, sj, Vj) in enumerate(svds):
            if sj.size == 0 or w0[j] <= 0 or weights[j] == 0:
                continue
            swj = weights[j] * sj
            c = np.zeros(sj.size)
            for i, (_, si, Vi) in enumerate(svds):
                if i == j or si.size == 0 or w0[i] <= 0 or weights[i] == 0:
                    continue
                ov = (Vj @ Vi.T) ** 2                      # (k, n) squared cosines
                swi = weights[i] * si
                c += ov @ (swi ** (2 * alpha) / w0[i])
            benefit.append(swj ** p / w0[j])
            inter.append(swj ** 2 * c)
            idx += [(m, j, k) for k in range(sj.size)]
    benefit = np.concatenate(benefit) if benefit else np.zeros(0)
    inter = np.concatenate(inter) if inter else np.zeros(0)
    if lam is None:
        mi = float(np.median(inter)) if inter.size else 0.0
        mb = float(np.median(benefit)) if benefit.size else 0.0
        # Paper default: lambda = M(benefit) / M(interference). Interference at round-off level
        # (orthogonal tasks) means there is nothing to trade off.
        lam = mb / mi if mi > 1e-9 * mb else 0.0
    g = benefit - lam * inter
    budget = rank * len(modules)
    order = np.argsort(-g)
    keep = [o for o in order[:budget] if g[o] > 0]
    chosen = {m: [[] for _ in loras] for m in modules}
    for o in keep:
        m, j, k = idx[o]
        chosen[m][j].append(k)
    sel = {}
    for m in modules:
        sel[m] = []
        for j, (U, s, Vt) in enumerate(comps[m]):
            ks = sorted(chosen[m][j])
            sel[m].append((U[:, ks], s[ks], Vt[ks]) if ks else None)
    info = {"alpha": alpha, "heterogeneity": h, "lambda": lam, "budget": budget, "kept": len(keep),
            "positive": int((g > 0).sum()), "candidates": int(g.size),
            "kept_per_task": [sum(len(chosen[m][j]) for m in modules) for j in range(len(loras))]}
    return sel, info


# ---------------------------------------------------------------- merge

def merge(loras, method, *, weights=None, rank=16, density=0.2, seed=0, alpha=None, lam=None):
    """loras: list of {module: (P, Q)}. Returns ({module: (P, Q)}, info)."""
    n = len(loras)
    weights = _weights_or_default(weights, n)
    modules = sorted(set().union(*[L.keys() for L in loras]))
    rng = np.random.default_rng(seed)
    info = {"method": method, "sources": n, "weights": weights}
    out = {}

    if method == "concat":
        for m in modules:
            parts = [(w * L[m][0], L[m][1]) for L, w in zip(loras, weights) if m in L]
            out[m] = (np.concatenate([p for p, _ in parts], 1), np.concatenate([q for _, q in parts], 0))
        return out, info

    if method == "linear":
        for m in modules:
            have = [(L[m], w) for L, w in zip(loras, weights) if m in L]
            r = {pq[0].shape[1] for pq, _ in have}
            if len(r) != 1:
                raise SystemExit("linear needs every source at the same rank; use concat or ta")
            # PEFT 'linear': A = sum sqrt(w_i) A_i, B = sum sqrt(w_i) B_i. The product holds every
            # weighted source update plus cross terms B_i A_j, which are noise.
            P = sum(math.sqrt(w) * pq[0] for pq, w in have)
            Q = sum(math.sqrt(w) * pq[1] for pq, w in have)
            out[m] = (P, Q)
        return out, info

    if method in ("ta", "ties", "dare"):
        info.update(rank=rank, density=density if method != "ta" else None)
        for m in modules:
            ds = [L[m][0] @ L[m][1] if m in L and method != "ta" else (0 if m in L else None) for L in loras]
            ws = [w for d, w in zip(ds, weights) if d is not None]
            ds = [d for d in ds if d is not None]
            if method == "ta":
                # Exact SVD of the summed update from the stacked factors (no dense SVD needed).
                have = [(L[m], w) for L, w in zip(loras, weights) if m in L]
                U, s, Vt = thin_svd(np.concatenate([w * pq[0] for pq, w in have], 1),
                                    np.concatenate([pq[1] for pq, _ in have], 0))
                out[m] = (U[:, :rank] * s[:rank], Vt[:rank])
                continue
            elif method == "ties":
                D = ties_dense(ds, ws, density)
            else:
                D = dare_dense(ds, ws, density, rng)
            out[m] = truncate(D, rank)
        return out, info

    if method.startswith("nu-"):
        op = method[3:]
        sel, nu = net_utility(loras, modules, rank, alpha=alpha, lam=lam, weights=weights)
        info.update(rank=rank, density=density if op != "ta" else None, net_utility=nu)
        for m in modules:
            kept = [(c, w) for c, w in zip(sel[m], weights) if c is not None]
            r_m = sum(c[1].size for c, _ in kept)
            if not kept:
                P0, Q0 = next(iter(L[m] for L in loras if m in L))
                out[m] = (np.zeros((P0.shape[0], 0)), np.zeros((0, Q0.shape[1])))
                continue
            if op == "ta":
                out[m] = (np.concatenate([w * U * s for (U, s, _), w in kept], 1),
                          np.concatenate([Vt for (_, _, Vt), _ in kept], 0))
                continue
            ds = [(U * s) @ Vt for (U, s, Vt), _ in kept]
            ws = [w for _, w in kept]
            D = ties_dense(ds, ws, density) if op == "ties" else dare_dense(ds, ws, density, rng)
            out[m] = truncate(D, r_m)
        return out, info

    raise SystemExit(f"unknown method {method}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sources", nargs="+", help="adapter or craft directories, all on one base")
    ap.add_argument("--method", choices=METHODS, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16, help="per-module rank budget (nu-*: mean over modules)")
    ap.add_argument("--weights", help="comma-separated per-source weights (default 1 each)")
    ap.add_argument("--density", type=float, default=0.2, help="TIES keep fraction / DARE keep probability")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=int, choices=[0, 1], help="Net Utility geometry exponent (default: by heterogeneity)")
    ap.add_argument("--lam", type=float, help="Net Utility interference weight (default: median ratio)")
    ap.add_argument("--base", help="base hash/identity for bare adapter inputs (required when any source lacks craft.toml)")
    a = ap.parse_args(argv)
    bases = [craft_base(s) for s in a.sources]
    meta_bases = [adapter_base_meta(s) if b is None else None for s, b in zip(a.sources, bases)]
    hashes = {b.get("hash") for b in bases if b and b.get("hash")}
    hashes |= {mb["hash"] for mb in meta_bases if mb and mb.get("hash")}
    identities = {mb["identity"] for mb in meta_bases if mb and mb.get("identity")}
    if len(hashes) > 1:
        raise SystemExit(f"sources are on different bases: {sorted(hashes)}")
    if len(identities) > 1:
        raise SystemExit(f"sources are on different bases (adapter_config identity): {sorted(identities)}")
    base_assertion = (a.base or "").strip() or None

    def verified_base(b, mb):
        return bool(b and b.get("hash")) or bool(mb and mb.get("hash"))

    if any(not verified_base(b, mb) for b, mb in zip(bases, meta_bases)) and base_assertion is None:
        raise SystemExit("bare adapter inputs need --base <base hash/identity> (craft.toml inputs carry their own base hash)")
    if base_assertion and hashes and base_assertion not in hashes:
        raise SystemExit(f"--base {base_assertion!r} does not match base hash(es) {sorted(hashes)}")
    if base_assertion and identities and not hashes:
        looks_like_hash = (base_assertion.startswith(("blake3:", "sha256:"))
                           or (len(base_assertion) == 64 and all(c in "0123456789abcdef" for c in base_assertion)))
        if not looks_like_hash and base_assertion not in identities:
            raise SystemExit(f"--base {base_assertion!r} does not match adapter_config base identity {sorted(identities)}")
    loras, cfgs = zip(*[load_lora(s) for s in a.sources])
    weights = [float(x) for x in a.weights.split(",")] if a.weights else None
    if weights and len(weights) != len(loras):
        raise SystemExit("--weights needs one value per source")
    mods, info = merge(list(loras), a.method, weights=weights, rank=a.rank, density=a.density, seed=a.seed,
                       alpha=a.alpha, lam=a.lam)
    base_id = base_assertion or (next(iter(hashes)) if len(hashes) == 1 else None)
    info["base"] = base_id
    keys = sorted({k for c in cfgs for k in c.get("lora_parameters", {}).get("keys", [])})
    cfg = dict(cfgs[0])
    cfg["lora_parameters"] = dict(cfg.get("lora_parameters", {}), keys=keys or None)
    cfg["num_layers"] = max(int(c.get("num_layers", 0)) for c in cfgs) or cfg.get("num_layers")
    src = []
    for s, b, mb in zip(a.sources, bases, meta_bases):
        h = hashlib.sha256((adapter_dir(s) / "adapters.safetensors").read_bytes()).hexdigest()
        src.append({"path": str(s), "adapters_sha256": h,
                    "base": (b or {}).get("hash") or (mb or {}).get("hash") or base_id})
    info["source_adapters"] = src
    info = save_lora(a.out, mods, cfg, info)
    print(json.dumps({k: v for k, v in info.items() if k not in ("ranks", "source_adapters")}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
