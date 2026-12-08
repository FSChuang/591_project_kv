#!/usr/bin/env python3
"""Build matched full-model B2 payloads from frozen Multi-task-5k queries.

The production NABC builder is unchanged.  Per-head capacities are read from
the corresponding frozen full-model B2 payload, preserving B2's legitimate
allocation (and its small historical byte-budget difference).  Workers own a
deterministic flat-head shard and are independently resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "8")

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
RG = BASE.parent
RESEARCH = RG.parent
OLD = RG / "fullmodel_benchmark"


def array_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode()); h.update(str(a.shape).encode()); h.update(a.view(np.uint8))
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--article", type=int, choices=(44, 49), required=True)
    ap.add_argument("--budget", choices=("std", "high"), required=True)
    ap.add_argument("--condition-tag", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--shards", type=int, default=8)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"

    old_tag = {("49", "std"): "C1", ("44", "std"): "C2", ("49", "high"): "C3", ("44", "high"): "C4"}[(str(args.article), args.budget)]
    old_dir = OLD / "checkpoints" / old_tag / "M1_B2"
    out = BASE / "full_model" / "comparators" / args.condition_tag / "M1_B2_MULTI5K"
    out.mkdir(parents=True, exist_ok=True)
    qdir = BASE / "full_model" / f"article_{args.article}" / "assets"

    sys.path[:0] = [str(RESEARCH / "d5_05_onpolicy_quality" / "code"),
                    str(RESEARCH / "fast_sm_nabc_efficiency" / "code"),
                    str(RESEARCH / "fast_sm_key_construction_improvement" / "trackA" / "code")]
    import b2_common as BC
    env = BC.B2Env(args.gpu); torch = env.torch
    art = env.load_article(args.article)
    ev_path = RESEARCH / "rg_hjkv_v1" / "code" / "core" / "evaluator.py"
    spec = importlib.util.spec_from_file_location("common_eval", ev_path)
    evaluator = importlib.util.module_from_spec(spec); spec.loader.exec_module(evaluator)
    import common as NC

    completed = []
    for flat in range(36 * 8):
        if flat % args.shards != args.shard:
            continue
        layer, head = divmod(flat, 8); tag = f"L{layer:02d}_H{head}"
        payload = out / f"{tag}.npz"; manifest = out / f"{tag}.json"
        if payload.exists() and manifest.exists() and json.loads(manifest.read_text()).get("status") == "DONE":
            completed.append(tag); continue
        t0 = time.perf_counter()
        with np.load(old_dir / f"{tag}.npz") as z:
            count = int(z["n_atoms"]) if "n_atoms" in z.files else int(z["K"].shape[0])
        with np.load(qdir / f"queries_{tag}.npz") as q:
            X = q["multi_5000_X"].copy(); ZF = q["multi_5000_Z_F"].copy()
            NF = q["multi_5000_N_F"].copy(); teacher = q["multi_5000_O"].copy()
        K1 = art["Kf"][layer][:, art["a0"]:art["stop"]].contiguous()[head:head + 1]
        V1 = art["Vf"][layer][:, art["a0"]:art["stop"]].contiguous()[head:head + 1]
        Q1 = torch.from_numpy(X).to(env.dev, dtype=torch.float32).mul(env.sd).unsqueeze(0).contiguous()
        alg = env.NI.NabcOptimized(lam=.1, rho=None, use_batched=True, use_per_layer_batching=True)
        alg.mode = "record"; alg.diag = {}
        muk, beta, VB, _ = alg.compute_compacted_cache_batched(K1, V1, Q1, count)
        torch.cuda.synchronize()
        K = muk[0].to(torch.bfloat16).float().cpu().numpy()
        V = VB[0].to(torch.bfloat16).float().cpu().numpy()
        b = beta[0].float().cpu().numpy()
        _, _, pred = evaluator.full_attention(X, K, V, b, Z_F=ZF, N_F=NF)
        fit = float(np.sqrt(np.sum((pred - teacher) ** 2) / max(np.sum(teacher ** 2), 1e-300)))
        np.savez(payload, K=K, V=V, b=b, n_atoms=count)
        rec = {"status": "DONE", "method": "frozen_B2_builder_Multi-task-5k", "tag": tag,
               "article": args.article, "budget": args.budget, "condition": args.condition_tag,
               "capacity_source": str(old_dir / f"{tag}.npz"), "n_atoms": count,
               "physical_bytes": count * 516, "fit_error": fit,
               "payload_hashes": {"K": array_hash(K), "V": array_hash(V), "b": array_hash(b)},
               "wall_s": time.perf_counter() - t0, "query_rows": len(X), "solver_stats": alg.stats}
        atomic_json(manifest, rec); completed.append(tag)
        print(tag, count, f"fit={fit:.6f}", f"wall={rec['wall_s']:.1f}s", flush=True)
    atomic_json(out / f"shard_{args.shard:02d}_status.json",
                {"status": "DONE", "shard": args.shard, "shards": args.shards, "heads": completed})


if __name__ == "__main__":
    main()
