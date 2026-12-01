# Tuned tiles for the batch-invariant matmul (`VA_TUNED=1`)

Most of the deterministic baseline's cost against ordinary vLLM is one kernel running on a default tile setting.
Giving vLLM tile settings for this model's shapes makes the baseline about 1.5x faster with the same outputs, and
changes which weight-decode route is fastest for the prover. `VA_TUNED=1` turns both on. The default (`VA_TUNED=0`)
is the published configuration, unchanged.

**Deterministic mode does not have to be this expensive.** Most of the gap between the deterministic baseline and
ordinary vLLM is not a cost of determinism itself: it comes from that one default tile setting. With tiles chosen
for the model's shapes the engine is still batch-invariant and still produces the same tokens, and the deterministic
baseline goes from about 2.1x slower than ordinary vLLM to about 1.3x slower. Deterministic mode, and the bit-for-bit
comparison against the baseline that the scheme relies on, can be kept at a much smaller cost.

All numbers: Qwen2.5-32B, one H200 NVL, vLLM 0.32.0, `reference.env`, 300 ShareGPT prompts, repository at 9dfbc91
plus this change.

Measured with this change and the repository's own scripts (`baseline_inference.sh`, `honest.sh h1`) on one fresh host,
1 Dec 2026 (raw host-to-device 56.52 GB/s, `NOISE_PATH OK`), one run each:

| | Published configuration | `VA_TUNED=1` |
|---|---|---|
| Deterministic baseline, tok/s | 1,141.0 | 1,786.3 |
| Verified inference, tok/s | 600.5 | 772.1 |
| Baseline outputs | reference | 300/300 identical to the published configuration |
| Verified against its baseline | 300/300, HONEST PASS | 300/300, HONEST PASS |
| Noise mean in the honest run, GB/s | 55.13 | 54.19 |

The rest of this page explains where that comes from. Its numbers are from three other rented hosts between 23 Nov
and 1 Dec, where the same changes were applied by script rather than through this code; most configurations have
one or two runs, and repeats agreed within 0.1–0.8%. Absolute tok/s differ by a few percent between hosts.

Against plain vLLM without `VLLM_BATCH_INVARIANT` (2,381 tok/s on this workload with the same 1,024-token cap,
measured on another host):

| | Published configuration | `VA_TUNED=1` |
|---|---|---|
| Deterministic baseline vs ordinary vLLM | about 2.1x slower | about 1.3x slower |
| Verified inference vs ordinary vLLM | about 3.95x slower | about 3.1x slower |
| Verified inference vs its own baseline | 1.90x slower | 2.31x slower |

The last row widens only because the baseline improved more than the prover did (+57% against +29%). With the
default-tile cost removed from both, it is a truer reading of the scheme's own overhead: what remains in a verified
step is weight decode and KV decode, which the table does not touch.

## Use

```bash
pip install -q --no-deps -e .            # once, on a box set up before this change: registers the varena_mm plugin
export VA_TUNED=1 VA_OUT=results/reproduce_tuned
bash scripts/reproduce/baseline_inference.sh
bash scripts/reproduce/honest.sh h1
```

- `VA_TUNED=1` sets `VARENA_MM_TUNED=1` (the table in `baselines/inference/tuned_matmul.py`),
  `VLLM_USE_BREAKABLE_CUDAGRAPH=0` and `VA_BFLY_AHEAD_M=1` (the prover decodes every W ahead).
- The baseline loads only the table, through the general plugin `varena_mm` (`VLLM_PLUGINS=varena_mm` instead of
  `none`). The prover gets it from the scheme's own plugin.
- `VARENA_MM_TUNED=<path>` loads a table written by `baselines/inference/mm_sweep.py` instead.
- The tokens are those of the published configuration, so an existing `base_stockdet` stays valid.
- There is no separate switch for vLLM's own uncompiled mode: export `VLLM_USE_BREAKABLE_CUDAGRAPH=1` with
  `VA_TUNED=1` to get it. Its tokens differ, so use a separate `VA_OUT`. On the host above it was no faster
  (1,776.5 baseline, 772.0 verified).
- Take floors (`floors.sh`) in the configuration you run: the honest run's noise rate was about 0.9 GB/s lower
  with `VA_TUNED=1` on the host above (see the caveats).
- The table is for Qwen2.5-32B's five shapes on Hopper. Other models fall through to vLLM's default tiles.

## Where the baseline's cost was

`VLLM_BATCH_INVARIANT=1` alone accounts for the gap to ordinary vLLM (2,390 tok/s without it, 1,152 with it and
nothing else; the 1,024-token cap contributes nothing). In that mode every linear layer runs vLLM's persistent
Triton matmul, which is 94% of baseline GPU time (47.3 s of 50.3 s kernel time on a 24-prompt slice, against
13.4 s for cuBLAS in the same run without the flag).

vLLM picks that kernel's tiles from a table keyed by weight shape and batch-size bucket
(`vllm/model_executor/determinism/batch_invariant_configs.py`). For Hopper it holds Qwen3-1.7B's shapes only.
Qwen2.5-32B falls back to one setting, 128 x 128 x 64 with 8 warps and 3 stages, at every batch size.

`mm_sweep.py` times a grid of tile settings per shape and batch size with `BLOCK_SIZE_K` fixed at 64 (the parameter
that sets the summation order). About 3,900 combinations: every one returned the same bits as the default, and row 0
was identical at every batch size with the chosen settings. Estimated matmul time per engine step (64 layers x four
matmuls, plus the output head):

| Batch | cuBLAS | Default tile | Tuned | Tuned vs default |
|---|---|---|---|---|
| 1 | 18.2 ms | 64.9 ms | 21.6 ms | 3.00x |
| 64 | 17.7 ms | 50.2 ms | 21.8 ms | 2.30x |
| 128 | 19.8 ms | 35.3 ms | 25.6 ms | 1.38x |
| 256 | 29.9 ms | 43.9 ms | 36.2 ms | 1.21x |
| 1,024 | 104.6 ms | 142.7 ms | 121.1 ms | 1.18x |

A table with two buckets (64 rows and below, above 64) gets 94% of the gain by the sweep's timings; it has not been
run in the engine.

## Why a table entry changes the outputs, and how `VA_TUNED=1` avoids it

With the table appended to vLLM and nothing else changed, the baseline runs at 1,759 tok/s but agrees with the
no-table baseline on only 130 of 300 prompts. The tile settings are not the cause:

| Table contains | Matches no-table baseline |
|---|---|
| Nothing, or an unrelated shape | 300/300 |
| `lm_head` only | 300/300 |
| Any one of `qkv`, `o`, `gate_up`, `down`, at the default tile | 130/300 |

`vllm/config/vllm.py` (`_uses_breakable_cudagraph_for_batch_invariance`) turns on breakable CUDA graphs and sets the
compile mode to NONE when batch-invariant mode is on and the table has an entry for one of the model's per-layer
shapes. Its comment gives the reason: a compiled forward would freeze the tile lookup at trace time (vLLM issue
#54243). Without compilation, Inductor's fused kernels (258 definitions in an 8-prompt run, SiLU-multiply and
embedding among them) are replaced by vLLM's native ones, which round differently. `lm_head` runs outside the
compiled forward and does not trigger the switch.

Three ways to run with the table:

| Baseline | tok/s | Matches no-table outputs |
|---|---|---|
| vLLM's default: compilation off (`VLLM_USE_BREAKABLE_CUDAGRAPH=1`) | 1,759 | 130/300 |
| `VLLM_USE_BREAKABLE_CUDAGRAPH=0` alone: compiled, one frozen tile | 1,316 | 300/300 |
| That plus the stock linear as an opaque operator (`VA_TUNED=1`) | 1,664 | 300/300 |

`tuned_matmul.install_opaque_linear` registers `linear_batch_invariant` as an operator with a fake (shape-only)
implementation. The compiled graph then calls it as a unit, its Python runs at CUDA-graph capture with the real
batch size, and the lookup is no longer frozen. The comment in `patches.py` (`enc_linear`) reports that an opaque
operator changed Inductor's fusions on Hopper; on the stock baseline path the outputs here were identical on all
300 prompts.

## Prover: decode everything ahead

The table alone lifts verified inference only from 602 to 686 tok/s. In the reference configuration `gate_up`
(58% of the per-layer weight bytes) runs on the fused decode-in-GEMM kernel at decode steps, which has its own
tiles, and was about half of a step. Once the stock matmul is fast, decoding into scratch and multiplying with it is
the cheaper route for every matrix. Per `gate_up` call: butterfly XOR 282 µs plus tuned matmul 150–288 µs, against
683–729 µs fused (M up to 128) and 892–901 µs (129–256).

| Prover configuration (with the table, uncompiled baseline) | tok/s |
|---|---|
| Reference routing (`VARENA_BFLY_AHEAD_M=512`, fused `gate_up`) | 686 |
| 64-row CTA for fused `gate_up` at M up to 64 | 713 |
| Everything decoded ahead (`VARENA_BFLY_AHEAD_M=1`) | 775 |
| Everything fused | 502 |
| Decode-ahead strips 32 / 64 / 270 / 540 / 1,080 MiB | 345 / 507 / 775 / 780 / 748 |

Every run above reproduces its baseline on 300 of 300 prompts and passes every check. With compilation kept
the same routing gave 745 tok/s on that host, 300/300 identical to the published outputs; the 4% gap sat at large
batches and prefill and was not a frozen tile choice (both modes launch the same matmul variants at the 256-row
graph size). On the host measured with this code the two modes were level (772.1 and 772.0).

## Where a verified step goes now

Kernel time per engine step from the prover's tracer (`VARENA_PROF_WINDOW`), all decode-ahead, mid-run, about 96 ms
per step; the tuned baseline's step is 29 ms.

| Component | Verified | Baseline |
|---|---|---|
| Weight decode into scratch (`bfly_xor_kernel`) | 37 ms | none |
| Matmul | 26 ms | 24 ms |
| Attention (`kernel_unified_attention`) | 27 ms, 419 µs per call | 3.2 ms, 50 µs per call |
| KV writes, gate waits, challenges, the rest | about 5 ms | about 2 ms |

- Attention is one launch per layer per step in both engines, and both use `TRITON_ATTN`. With the KV encode and
  decode patched out (an experiment, not in this change; it fails `mchase_replay` as it must) attention drops to
  107 µs per call and verified inference reaches 852 tok/s. `VARENA_KVENC=fmix` gives 828 and also fails
  `mchase_replay`. So the in-kernel KV keystream costs about 10% of verified throughput.
- Prefill steps take about 203 ms in every configuration and are about a quarter of a run.

## Not tested, and caveats

- No cheater was run against `VA_TUNED=1`, and floors and verdicts were not re-measured in this configuration. The
  verifier is unchanged, but the honest run's noise rate is about 0.9 GB/s lower (55.13 to 54.19 GB/s mean), so
  per-host floors would move. The README puts the unverified link bandwidth at about 1 GB/s, so a shift of this
  size is not small: the cheaters, `max_shard` in particular, need to be rerun against floors taken in this
  configuration before it could become the default. Why the rate drops was not investigated. This is why
  `VA_TUNED` is off by default.
- One model, one workload, H200 NVL only. The table was chosen from single-kernel timings.
- "Batch-invariant" for the tuned configuration rests on the kernel-level check, two schedules of the baseline (128
  and 256 concurrent sequences, 300/300 identical) and the prover's different schedule reproducing the baseline.
- RL and pretraining were not run with the table, and they may not work with it. The opaque operator has no
  gradient formula, and with `VARENA_TRITON_GEMM=1` the scheme plugin's `aten::linear` override resolves to it, so
  anything that trains through that path (the RL baseline, the RL cheater) may fail under `VA_TUNED=1`. This is
  reasoning from the code, not a test result. Restricting the operator to inference would be a small change; it was
  left out because it could not be tested.
- `--max-batched-tokens 2048` with a pad probe taken at 1,024 runs out of GPU memory; not pursued.

## Questions this raises

- Is the weight-decode cost (37 ms per step, now the largest item) a deliberate margin for inference as it is for
  RL? If so, decode-ahead at memory bandwidth is close to the floor for the weight path.
- Would a cheaper KV keystream that still passes `mchase_replay` be acceptable?
