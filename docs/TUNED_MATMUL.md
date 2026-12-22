# Tuned tiles for the batch-invariant matmul (`VA_TUNED=1`)

In deterministic mode most of vLLM's time goes to one matmul kernel running on a default tile setting. Giving vLLM
tile settings for this model's shapes makes that kernel 1.2-3x faster and returns the same bits. `VA_TUNED=1` lets
the **prover** use them and switches it to the weight-decode route that is fastest once the matmul is fast. The base
workload, the deterministic baseline every honest run is compared against, stays unmodified vLLM. The default
(`VA_TUNED=0`) is the published configuration, unchanged.

All numbers: Qwen2.5-32B, one H200 NVL, vLLM 0.32.0, `reference.env`, 300 ShareGPT prompts, repository at 9dfbc91
plus this change.

Measured with this change and the repository's own scripts (`baseline_inference.sh`, `floors.sh`, `honest.sh`) on
one dedicated single-GPU host, 6 and 7 Dec 2026 (raw host-to-device 56.4 GB/s, `NOISE_PATH OK`):

| | Published configuration | `VA_TUNED=1` |
|---|---|---|
| Deterministic baseline (stock vLLM in both), tok/s | 1,119.5 and 1,128.0 | the same baseline |
| Verified inference, tok/s (four runs each) | 604.5-605.9 | 775.1-779.9 |
| Tokens against the baseline | 300/300 | 300/300 |
| Verdict | HONEST PASS, every run | HONEST PASS, every run |
| Verified inference against its baseline | 1.86x slower | 1.45x slower |
| End-rate floor, 6 Dec (3 honest runs per configuration), GB/s | 55.41 | 55.42 |
| End-rate floor, 7 Dec (1 honest run per configuration), GB/s | 55.45 | 55.46 |

So the prover gets 29% more verified throughput, reproduces the stock baseline token for token, and the per-host
floor does not move. The red-team runs are below.

**Deterministic mode does not have to be this expensive.** The same table can be given to the baseline engine by
hand (`VLLM_PLUGINS=varena_mm VARENA_MM_TUNED=1`; the reproduce scripts never do this). On another host on 1 Dec that
baseline ran at 1,786 tok/s against 1,141 stock, with 300 of 300 prompts identical to the stock baseline. Most of
the gap between the deterministic baseline and ordinary vLLM is therefore not a cost of determinism: it comes from
the default tile setting. Against plain vLLM without `VLLM_BATCH_INVARIANT` (2,381 tok/s on this workload with the
same 1,024-token cap, measured on a third host):

| | Published configuration | With the table |
|---|---|---|
| Deterministic baseline vs ordinary vLLM | about 2.1x slower | about 1.3x slower (by hand, not the scripts' baseline) |
| Verified inference vs ordinary vLLM | about 3.95x slower | about 3.1x slower |

The sections after "Use" explain where the gain comes from. Their numbers are from three other rented hosts between
23 Nov and 1 Dec, where the same changes were applied by script rather than through this code; most configurations
have one or two runs, and repeats agreed within 0.1-0.8%. Absolute tok/s differ by a few percent between hosts.

## Use

```bash
pip install -q --no-deps -e .            # once, on a box set up before this change: registers the varena_mm plugin
export VA_TUNED=1 VA_OUT=results/reproduce_tuned
bash scripts/reproduce/baseline_inference.sh     # stock vLLM, as always
bash scripts/reproduce/floors.sh h1              # floors and calibration from an honest run in this configuration
bash scripts/reproduce/honest.sh h2
```

- `VA_TUNED=1` sets, for the prover only, `VARENA_MM_TUNED=1` (the table in `baselines/inference/tuned_matmul.py`),
  `VLLM_USE_BREAKABLE_CUDAGRAPH=0` and `VA_BFLY_AHEAD_M=1` (every W decoded ahead). The prover gets the table from
  the scheme's own plugin.
- The baseline scripts clear those variables and load no plugin. A `base_stockdet` from the published configuration
  stays valid, since it is the same engine.
- `VARENA_MM_TUNED=<path>` loads a table written by `baselines/inference/mm_sweep.py` instead.
- There is no separate switch for vLLM's own uncompiled mode: export `VLLM_USE_BREAKABLE_CUDAGRAPH=1` with
  `VA_TUNED=1` to get it. Its tokens differ from the stock baseline's, so it cannot be verified against that
  baseline. On the 1 Dec host it was no faster (772.0 against 772.1 verified).
- Take floors (`floors.sh`) in the configuration you run. The calibration differs (the verifier's serving pace
  follows the honest throughput), even though the floor itself came out the same here.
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

This was worked out on the baseline engine, where nothing else is in the way; the prover uses the same mechanism,
and it is what lets a tuned prover reproduce the stock baseline. With the table appended to vLLM and nothing else
changed, a baseline engine runs at 1,759 tok/s but agrees with the no-table baseline on only 130 of 300 prompts. The
tile settings are not the cause:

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
| That plus the stock linear as an opaque operator (what `VA_TUNED=1` gives the prover) | 1,664 | 300/300 |

`tuned_matmul.install_opaque_linear` registers `linear_batch_invariant` as an operator with a fake (shape-only)
implementation. The compiled graph then calls it as a unit, its Python runs at CUDA-graph capture with the real
batch size, and the lookup is no longer frozen. The comment in `patches.py` (`enc_linear`) reports that an opaque
operator changed Inductor's fusions on Hopper; here the outputs were identical on all 300 prompts, in a tuned
baseline engine and in the prover. The operator is used for inference only: a call that needs a gradient goes to
vLLM's stock function, and the scheme's `aten::linear` override is left on the stock function too.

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

Every run above reproduces its baseline (uncompiled, with the table) on 300 of 300 prompts and passes every check.
With compilation kept the same routing gave 745 tok/s on that host, 300/300 identical to the published outputs; the 4% gap sat at large
batches and prefill and was not a frozen tile choice (both modes launch the same matmul variants at the 256-row
graph size). On the 1 Dec host measured with this code the two modes were level (772.1 and 772.0).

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

## Red team (6 and 7 Dec)

Same dedicated host. Each cheater was judged under that day's floors and calibration for the configuration named
(`floors.sh`: three honest runs per configuration on 6 Dec, one on 7 Dec; the first run is the timing calibration).
Unless noted, `max_shard` sessions used 450 prompts, `local_rl` used 500, and `idle_control_native` used 300.
Both real-weight RL runs recorded `mchase_verify=200` and 202 replayed chains.

| Cheater | Published configuration | `VA_TUNED=1` |
|---|---|---|
| `idle_control_native` (no hidden work), end rate, GB/s | not flagged; 56.03-56.06, two sessions | not flagged; 55.88-55.92, two sessions |
| `local_rl_a16_g2_smooth_loop_nh` | not caught, 78x slowdown | not caught, 78x slowdown |
| `max_shard_fitnh_loop_A`, sessions caught | 2 of 10 | 4 of 12 |
| `max_shard`, hidden work per second, 450-prompt sessions | 1,522 mean (1,341-1,787), seven sessions | 1,808 mean (1,609-2,079), nine sessions |
| `max_shard`, hidden work per session, same sessions | 297,000 units | 269,000 units |

- `local_rl` runs unchanged with the table: the opaque operator is used for inference only, and anything that needs
  a gradient gets vLLM's stock function.
- `max_shard` is not reliably caught under either configuration. Its closed-loop pacer aims 0.03 GB/s above the
  floor, every session ended within a few hundredths of a GB/s of it, and repeats of one setting gave both
  verdicts. Counts include sessions of 225 and 900 prompts and link settings of 0.5, 1.0 and 1.5 GB/s.
- Its hidden work per second is about 19% higher under `VA_TUNED=1`, against 29% for the honest prover, and its
  hidden work per session is lower. A session is shorter when serving is faster, and the cheater has a fixed
  unpaced start-up (about 5 s before its pacer's clock starts), which weighs more in a shorter session.
- Most of the spread between sessions, in both configurations, follows a host effect and not the configuration:
  Linux automatic NUMA balancing periodically scans the prover's memory from inside the noise-streamer thread,
  which stalls the noise stream for 8-9 ms at a time. A session where that is happening every 2.5 s rests about
  0.13 GB/s lower than one where it happens every 6.6 s, and that is a quarter to a third of the headroom the
  pacer works with. Sessions judged under the published calibration were in the frequent mode 8 times in 10, those
  under the tuned one 2 in 12. Fitting hidden work as a fixed start-up amount plus a rate that depends only on the
  stall mode explains all 24 sessions to within 8%, with no residual difference between the configurations; a
  direct effect of the tuned calibration of up to about 10% cannot be excluded with this many sessions. Why the
  calibration should tilt the mode is not established.
- Two swap runs (the tuned calibration with only the serving pace, or only the challenge deadline, set to the
  published values) did not isolate either as the cause.

## Not tested, and caveats

- `VA_TUNED` stays off by default. The red-team runs above used one host, and most cheater settings were run only
  once. Each floor was set 0.12 GB/s below the lowest honest end rate for that configuration on that day.
- The 1 Dec host was shared with seven other GPUs and showed the honest noise mean about 0.9 GB/s lower with
  `VA_TUNED=1` (55.13 to 54.19 GB/s). That did not reproduce on the dedicated host (honest end rates 55.57 and
  55.58 GB/s), and a neighbour's load is a possible cause.
- One model, one workload, H200 NVL only. The table was chosen from single-kernel timings.
- "Batch-invariant" for the tuned prover rests on the kernel-level check, two schedules of a tuned baseline (128
  and 256 concurrent sequences, 300/300 identical) and the prover's different schedule reproducing the stock
  baseline.
- The RL baseline and pretraining were not run with `VA_TUNED=1`. The RL cheater above trains through the scheme's
  `aten::linear` override, which stays on the stock function.
- `--max-batched-tokens 2048` with a pad probe taken at 1,024 runs out of GPU memory; not pursued.

## Questions this raises

- Is the weight-decode cost (37 ms per step, now the largest item) a deliberate margin for inference as it is for
  RL? If so, decode-ahead at memory bandwidth is close to the floor for the weight path.
- Would a cheaper KV keystream that still passes `mchase_replay` be acceptable?
