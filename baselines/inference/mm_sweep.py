"""Sweep tile settings of vLLM's batch-invariant Triton matmul for one model's linear shapes (docs/TUNED_MATMUL.md).

For every weight shape (N, K) of the model and every batch-size bucket M, time the default setting
(128 x 128 tiles, 8 warps, 3 stages), a grid of alternatives, and cuBLAS (the ceiling), and check that every
alternative returns the same bits as the default. BLOCK_SIZE_K stays fixed per run (--bk): it is the parameter
that sets the summation order.

  VLLM_BATCH_INVARIANT=1 python baselines/inference/mm_sweep.py --model $VA_MODEL --out results/mm --bk 64

Writes <out>/sweep_bk<bk>.json (every measurement) and <out>/tuned_bk<bk>.json (best bit-identical setting per
shape and bucket; pass its path as VARENA_MM_TUNED, or copy it into baselines/inference/tuned_matmul.py).
Timing is GPU time: each measurement replays a CUDA graph holding REP back-to-back launches, so Python launch
overhead is excluded (as inside vLLM, where these kernels run in CUDA graphs). Falls back to plain timing if
graph capture fails; the mode used is printed and stored. About 45 minutes for Qwen2.5-32B on one H200; nothing
else may run on the GPU meanwhile.
"""
import argparse
import itertools
import json
import os
import sys
import time

import torch
import triton

import vllm.model_executor.determinism.batch_invariant as bi

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="")
ap.add_argument("--out", default="results/mm")
ap.add_argument("--bk", type=int, default=64)
ap.add_argument("--ms", default="1,4,8,16,32,64,128,256,512,1024")
ap.add_argument("--quick", type=int, default=0, help="1 = tiny grid (smoke test)")
ap.add_argument("--top", type=int, default=6, help="settings re-timed precisely per shape and M")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device("cuda:0")
NUM_SMS = int(bi.num_compute_units(0))
MS = [int(x) for x in a.ms.split(",")]
DEFAULT = (128, 128, 8, 3)               # block_m, block_n, num_warps, num_stages


def shapes():
    """(name, N, K, calls per engine step) for the model's linears as vLLM builds them (q/k/v and gate/up merged)."""
    h, inter, nh, nkv, vocab, layers = 5120, 27648, 40, 8, 152064, 64      # Qwen2.5-32B
    if a.model and os.path.exists(os.path.join(a.model, "config.json")):
        c = json.load(open(os.path.join(a.model, "config.json")))
        h, inter, nh = c["hidden_size"], c["intermediate_size"], c["num_attention_heads"]
        nkv, vocab, layers = c.get("num_key_value_heads", nh), c["vocab_size"], c["num_hidden_layers"]
    hd = h // nh
    return [("qkv", (nh + 2 * nkv) * hd, h, layers), ("o", h, nh * hd, layers), ("gate_up", 2 * inter, h, layers),
            ("down", h, inter, layers), ("lm_head", vocab, h, 1)]


def cfg_dict(c):
    return {"BLOCK_SIZE_M": c[0], "BLOCK_SIZE_N": c[1], "BLOCK_SIZE_K": a.bk, "GROUP_SIZE_M": 8,
            "num_warps": c[2], "num_stages": c[3]}


def mm(x, b, c, out):
    """vLLM's matmul_persistent with an explicit tile setting (same launch as the wrapper, no bias)."""
    M, K = x.shape
    N = b.shape[1]

    def grid(META):
        return (min(NUM_SMS, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])),)

    bi.matmul_kernel_persistent[grid](
        x, b, out, None, M, N, K, x.stride(0), x.stride(1), b.stride(0), b.stride(1), out.stride(0), out.stride(1), 1,
        NUM_SMS=NUM_SMS, A_LARGE=x.numel() > 2**31, B_LARGE=b.numel() > 2**31, C_LARGE=out.numel() > 2**31,
        HAS_BIAS=False, **cfg_dict(c))
    return out


MODE = {"graph": 0, "plain": 0}


def gpu_time(fn, target_s, reps):
    """Seconds per call of fn (GPU time). fn must write into preallocated outputs."""
    fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    one = max(time.perf_counter() - t, 2e-5)
    REP = max(2, min(64, int(0.01 / one) + 1))
    g = None
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(REP):
                fn()
        g.replay()
        torch.cuda.synchronize()
    except Exception:
        g = None
    n = max(2, min(400, int(target_s / (one * (REP if g is not None else 1))) + 1))
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            g.replay() if g is not None else fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t) / (n * (REP if g is not None else 1)))
    MODE["graph" if g is not None else "plain"] += 1
    del g
    return best


def grid_for(M):
    p2 = 1
    while p2 < M:
        p2 *= 2
    bms = [b for b in (16, 32, 64, 128) if b <= max(32, p2) and b >= min(128, p2) // 8]
    if a.quick:
        return sorted({DEFAULT, (bms[0], 128, 8, 3), (bms[-1], 256, 4, 4)})
    return sorted(set(itertools.product(bms, (64, 128, 256), (4, 8), (2, 3, 4, 5))) | {DEFAULT})


def bits_equal(u, v):
    return bool(torch.equal(u.view(torch.int16), v.view(torch.int16)))


print(f"GPU {torch.cuda.get_device_name(0)} NUM_SMS {NUM_SMS} bk {a.bk} torch {torch.__version__} triton {triton.__version__}", flush=True)
T0 = time.time()
res = {"gpu": torch.cuda.get_device_name(0), "num_sms": NUM_SMS, "bk": a.bk, "ms": MS, "shapes": {}, "broken": {}}
BROKEN = {}                                # setting -> error (does not compile / launch on this GPU)
torch.manual_seed(0)
for name, N, K, per_step in shapes():
    w = (torch.randn(N, K, device=dev, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    b = w.t()                               # what linear_batch_invariant passes: a transposed view of the weight
    xall = torch.randn(max(MS), K, device=dev, dtype=torch.float32).to(torch.bfloat16)
    key = f"{N}x{K}"
    res["shapes"][key] = {"name": name, "per_step": per_step, "m": {}}
    for M in MS:
        x = xall[:M].contiguous()
        out = torch.empty((M, N), device=dev, dtype=torch.bfloat16)
        ref = mm(x, b, DEFAULT, torch.empty_like(out)).clone()
        t_cublas = gpu_time(lambda: torch.mm(x, b, out=out), 0.06, 3)
        quick = []
        for c in grid_for(M):
            if c in BROKEN:
                continue
            try:
                y = mm(x, b, c, out)
                same = bits_equal(y, ref)
                quick.append((gpu_time(lambda: mm(x, b, c, out), 0.02, 1), c, same))
            except Exception as e:
                BROKEN[c] = f"{type(e).__name__}: {str(e)[:120]}"
                print(f"  setting {c} unusable: {BROKEN[c]}", flush=True)
        quick.sort()
        keep = [q for q in quick if q[2]][:a.top]
        if DEFAULT not in [q[1] for q in keep]:
            keep += [q for q in quick if q[1] == DEFAULT]
        fine = sorted((gpu_time(lambda: mm(x, b, c, out), 0.08, 3), c) for _, c, _ in keep)
        t_def = [t for t, c in fine if c == DEFAULT][0]
        if fine[0][0] > 0.98 * t_def:        # within noise of the default: keep the default
            fine = [(t_def, DEFAULT)] + [f for f in fine if f[1] != DEFAULT]
        nd = [q for q in quick if not q[2]]
        res["shapes"][key]["m"][str(M)] = {
            "cublas_us": t_cublas * 1e6, "default_us": t_def * 1e6, "best_us": fine[0][0] * 1e6, "best": list(fine[0][1]),
            "fine": [[t * 1e6, list(c)] for t, c in fine], "quick": [[t * 1e6, list(c), s] for t, c, s in quick],
            "not_identical": [list(q[1]) for q in nd]}
        print(f"{name:8s} {key:13s} M={M:<5d} cublas {t_cublas * 1e6:8.1f}us default {t_def * 1e6:8.1f}us best {fine[0][0] * 1e6:8.1f}us"
              f" {fine[0][1]}  default/best {t_def / fine[0][0]:.2f}x best/cublas {fine[0][0] / t_cublas:.2f}x"
              f" tried {len(quick)} not-identical {len(nd)}  +{time.time() - T0:.0f}s", flush=True)
        del out, ref
    # batch invariance of the chosen table: row 0 must have the same bits at every M
    rows = []
    for M in MS:
        c = tuple(res["shapes"][key]["m"][str(M)]["best"])
        rows.append(mm(xall[:M].contiguous(), b, c, torch.empty((M, N), device=dev, dtype=torch.bfloat16))[0].clone())
    inv = all(bits_equal(r, rows[0]) for r in rows)
    res["shapes"][key]["row0_same_bits_all_m"] = inv
    print(f"{name:8s} {key:13s} row 0 identical at every M with the chosen settings: {inv}", flush=True)
    del w, b, xall, rows
    torch.cuda.empty_cache()

res["broken"] = {str(k): v for k, v in BROKEN.items()}
res["timing_mode"] = MODE
print(f"timing mode counts {MODE} (graph = GPU time only)")
print("\nEstimated matmul time per engine step (ms): layers x (qkv + o + gate_up + down) + lm_head")
print(f"{'M':>6s} {'cublas':>9s} {'default':>9s} {'tuned':>9s} {'default/tuned':>14s} {'tuned/cublas':>13s}")
est = {}
for M in MS:
    tot = {"cublas_us": 0.0, "default_us": 0.0, "best_us": 0.0}
    for key, s in res["shapes"].items():
        for f in tot:
            tot[f] += s["per_step"] * s["m"][str(M)][f]
    est[str(M)] = {f: v / 1e3 for f, v in tot.items()}
    print(f"{M:6d} {tot['cublas_us'] / 1e3:9.2f} {tot['default_us'] / 1e3:9.2f} {tot['best_us'] / 1e3:9.2f}"
          f" {tot['default_us'] / tot['best_us']:13.2f}x {tot['best_us'] / tot['cublas_us']:12.2f}x")
res["step_estimate_ms"] = est
json.dump(res, open(os.path.join(a.out, f"sweep_bk{a.bk}.json"), "w"))
try:
    from vllm.model_executor.determinism import batch_invariant_configs as _bc
    from vllm.platforms import current_platform as _cp
    FAMILY = _bc._get_tuned_matmul_arch_family(_cp.get_device_capability()) or "hopper"
except Exception:
    FAMILY = "hopper"
tuned = {FAMILY: {key: {"block_k": a.bk, "m_buckets": [[M, s["m"][str(M)]["best"]] for M in MS]}
                    for key, s in res["shapes"].items()}}
json.dump(tuned, open(os.path.join(a.out, f"tuned_bk{a.bk}.json"), "w"), indent=1)
print(f"\nwrote {a.out}/sweep_bk{a.bk}.json and {a.out}/tuned_bk{a.bk}.json in {time.time() - T0:.0f}s")
print("TABLE " + json.dumps(tuned))
print("SWEEP_DONE")
