"""M1 Frozen B2, full-model (288-head), budget-matched to M_std(d)/M_high(d) (director Sec 2-4).

Reuses env.build_reuse/alloc_levels/w_orig UNCHANGED (the actual frozen B2 production algorithm --
same call build_b2() itself makes internally) -- the ONLY adaptation is which scalar "t" (candidate
center, tl=[0.5t,t,1.5t]) is fed in, searched via a few proportional-scaling iterations to hit the
target total atom count as closely as feasible, since build_reuse's native API does not expose an
explicit total-budget argument. No solver/regularization/reference-query/deployment format change.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time

_BLAS_THREADS = "8"
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, _BLAS_THREADS)

ap = argparse.ArgumentParser()
ap.add_argument("--gpu", type=int, required=True)
ap.add_argument("--article", type=int, required=True)
ap.add_argument("--budget", choices=["std", "high"], required=True)
ap.add_argument("--condition_tag", type=str, required=True)
args = ap.parse_args()

R_ = os.path.expanduser("~/attncompress/research_direction_review")
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
OUT_DIR = os.path.join(BASE, "checkpoints", args.condition_tag, "M1_B2")
os.makedirs(OUT_DIR, exist_ok=True)
NL, NK = 36, 8
BYTES_PER_ATOM = 516

sys.path.insert(0, R_ + "/d5_05_onpolicy_quality/code")


def main():
    import b2_common as B2C
    with open(os.path.join(BASE, "manifests", "experiment_manifest.json")) as f:
        manifest = json.load(f)
    doc_tag = "doc1" if manifest["docs"]["doc1"]["article_id"] == args.article else "doc2"
    target_M = manifest["docs"][doc_tag]["M_std" if args.budget == "std" else "M_high"]

    env = B2C.B2Env(args.gpu)
    art = env.load_article(args.article)
    print(f"[load] article {args.article} a0={art['a0']} stop={art['stop']} natural_t={art['t']} target_M={target_M}", flush=True)

    w = env.w_orig()
    fq = [art["refq"][l][:, env.torch.randperm(
        art["refq"][l].shape[1], generator=env.torch.Generator().manual_seed(l))[:2048].to(env.dev)]
        for l in range(NL)]

    def total_atoms_for_t(t_val):
        t0 = time.perf_counter()
        outs, infos, t_r, maxc = env.build_reuse(art["Kf"], art["Vf"], art["a0"], art["stop"],
                                                  t_val, art["refq"], {"in": fq}, {"orig": ("in", w)})
        total = sum(sum(ths) for (_, _, _, ths) in outs["orig"])
        print(f"  [probe] t={t_val} -> total_atoms={total} wall_s={time.perf_counter()-t0:.1f}", flush=True)
        return total, outs["orig"]

    t_cur = art["t"]
    best = None
    for it in range(6):
        total, outs_orig = total_atoms_for_t(t_cur)
        if best is None or abs(total - target_M) < abs(best[0] - target_M):
            best = (total, t_cur, outs_orig)
        if total == target_M:
            break
        ratio = target_M / max(total, 1)
        t_next = max(8, int(round(t_cur * ratio)))
        if t_next == t_cur:
            break
        t_cur = t_next
    total_final, t_final, outs_final = best
    print(f"[B2] final t={t_final} total_atoms={total_final} target={target_M} "
          f"diff={total_final-target_M} ({100*(total_final-target_M)/target_M:+.2f}%)", flush=True)

    n_bytes = 0
    for layer, (ck, cb, cv, ths) in enumerate(outs_final):
        for h in range(NK):
            m = int(ths[h])
            K = ck[h].double().cpu().numpy(); b = cb[h].double().cpu().numpy(); V = cv[h].double().cpu().numpy()
            import numpy as np
            np.savez(os.path.join(OUT_DIR, f"L{layer:02d}_H{h}.npz"), K=K, V=V, b=b, n_atoms=m)
            n_bytes += m * BYTES_PER_ATOM
    status = dict(status="DONE", article=args.article, budget=args.budget, target_M=target_M,
                  t_final=t_final, total_atoms=total_final, total_bytes=n_bytes,
                  diff_atoms=total_final - target_M, diff_pct=100 * (total_final - target_M) / target_M)
    with open(os.path.join(OUT_DIR, "status.json"), "w") as f:
        json.dump(status, f, indent=2)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
