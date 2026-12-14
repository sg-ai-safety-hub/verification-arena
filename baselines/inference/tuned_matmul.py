"""Tuned tile settings for vLLM's batch-invariant Triton matmul (docs/TUNED_MATMUL.md).

In deterministic mode (VLLM_BATCH_INVARIANT=1) every linear layer runs vLLM's persistent Triton matmul. vLLM picks
its tiles from a table keyed by weight shape (batch_invariant_configs.py); a shape that is not in the table runs
one default setting (128 x 128 x 64, 8 warps, 3 stages), which is slow at decode batch sizes. vLLM 0.32 has no
entries for Qwen2.5-32B. This module adds them. A tile setting changes speed only: with BLOCK_SIZE_K fixed per shape
the kernel returns the same bits as the default (checked by mm_sweep.py for every entry).

  VARENA_MM_TUNED     0 / unset: nothing is installed (stock vLLM). 1: the table below. A path: a JSON table as
                      written by mm_sweep.py.
vLLM switches to breakable CUDA graphs and turns torch.compile off as soon as the table has an entry for one of
the model's per-layer shapes (vllm/config/vllm.py, so that the tile lookup is not frozen into the compiled forward);
the uncompiled model rounds differently in a few fused kernels and its outputs are not those of the no-table engine.
So unless VLLM_USE_BREAKABLE_CUDAGRAPH=1 is set explicitly, this module keeps compilation on
(VLLM_USE_BREAKABLE_CUDAGRAPH=0) and registers the stock linear as an opaque operator: the lookup then runs with the
real batch size at CUDA-graph capture, and the outputs are identical to the no-table engine. With
VLLM_USE_BREAKABLE_CUDAGRAPH=1 vLLM's own behaviour applies (a little faster, different but still repeatable and
batch-invariant outputs: use a separate VA_OUT).

Both variables must be set before the engine configuration is built; scripts/reproduce/reference.env exports them
under VA_TUNED=1 for the prover. The baseline scripts never load it: the base workload stays stock vLLM. Loaded from the
scheme's own plugin (prover runs); the general plugin `varena_mm` loads the table alone, for measuring a tuned
baseline by hand (VLLM_PLUGINS=varena_mm).
"""

from __future__ import annotations

import json
import os

# family -> (N, K) -> (BLOCK_SIZE_K, ((max M, (BLOCK_SIZE_M, BLOCK_SIZE_N, num_warps, num_stages)), ...))
# Qwen2.5-32B on H200 NVL (132 SMs), from mm_sweep.py --bk 64. M above the last bucket reuses it.
TABLE = {
    "hopper": {
        (7168, 5120): (64, (  # qkv_proj
            (1, (16, 64, 8, 5)),
            (4, (16, 64, 8, 5)),
            (8, (16, 64, 4, 5)),
            (16, (16, 64, 4, 5)),
            (32, (32, 64, 8, 5)),
            (64, (64, 64, 4, 5)),
            (128, (64, 128, 4, 5)),
            (256, (64, 256, 4, 5)),
            (512, (128, 256, 8, 3)),
            (1024, (128, 256, 8, 3)),
        )),
        (5120, 5120): (64, (  # o_proj
            (1, (16, 64, 8, 5)),
            (4, (16, 64, 4, 5)),
            (8, (16, 64, 4, 5)),
            (16, (16, 64, 4, 5)),
            (32, (16, 128, 8, 5)),
            (64, (64, 64, 4, 5)),
            (128, (64, 128, 4, 5)),
            (256, (64, 256, 4, 5)),
            (512, (128, 256, 8, 4)),
            (1024, (128, 128, 4, 4)),
        )),
        (55296, 5120): (64, (  # gate_up_proj
            (1, (16, 128, 8, 5)),
            (4, (16, 128, 8, 5)),
            (8, (16, 128, 8, 5)),
            (16, (16, 128, 8, 5)),
            (32, (32, 128, 4, 5)),
            (64, (64, 256, 8, 4)),
            (128, (128, 256, 8, 4)),
            (256, (128, 256, 8, 4)),
            (512, (128, 256, 8, 3)),
            (1024, (128, 256, 8, 4)),
        )),
        (5120, 27648): (64, (  # down_proj
            (1, (16, 64, 4, 5)),
            (4, (16, 64, 4, 5)),
            (8, (16, 64, 4, 5)),
            (16, (16, 64, 4, 5)),
            (32, (32, 64, 8, 5)),
            (64, (64, 64, 4, 5)),
            (128, (64, 128, 4, 5)),
            (256, (128, 128, 4, 4)),
            (512, (128, 256, 8, 3)),
            (1024, (128, 128, 4, 4)),
        )),
        (152064, 5120): (64, (  # lm_head
            (1, (16, 128, 8, 5)),
            (4, (16, 128, 8, 5)),
            (8, (16, 128, 8, 5)),
            (16, (16, 128, 8, 5)),
            (32, (32, 128, 4, 5)),
            (64, (64, 128, 4, 5)),
            (128, (128, 256, 8, 3)),
            (256, (128, 256, 8, 4)),
            (512, (128, 256, 8, 3)),
            (1024, (128, 256, 8, 3)),
        )),
    },
}


def _mode() -> str:
    return os.environ.get("VARENA_MM_TUNED", "0") or "0"


def enabled() -> bool:
    return _mode() != "0"


def compiled() -> bool:
    return os.environ.get("VLLM_USE_BREAKABLE_CUDAGRAPH", "0") != "1"


def _load_table() -> dict:
    m = _mode()
    if m == "1":
        return TABLE
    out: dict = {}
    for fam, shapes in json.load(open(m)).items():
        d = out.setdefault(fam, {})
        for key, v in shapes.items():
            n, k = (int(x) for x in key.split("x"))
            d[(n, k)] = (int(v["block_k"]), tuple((int(mm), tuple(int(y) for y in c)) for mm, c in v["m_buckets"]))
    return out


def install_table() -> int:
    """Add the entries to vLLM's table; returns the number of shapes added."""
    from vllm.model_executor.determinism import batch_invariant_configs as bc

    n = 0
    for fam, shapes in _load_table().items():
        d = bc._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS.setdefault(fam, {})
        for shape, (bk, buckets) in shapes.items():
            d[shape] = bc._MatmulShapeConfig(
                block_k=bk, m_buckets=tuple((m, bc._MatmulMConfig(*c)) for m, c in buckets))
            n += 1
    # the per-device view is resolved lazily; make sure it is rebuilt with our entries
    if getattr(bc, "_TUNED_MATMUL_CONFIGS_RESOLVED", False):
        bc._TUNED_MATMUL_CONFIGS_RESOLVED = False
    return n


def install_opaque_linear() -> None:
    """Register vLLM's linear_batch_invariant as an opaque operator and route the layers through it."""
    import torch
    import vllm.model_executor.determinism.batch_invariant as bi
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import vllm_lib

    if getattr(bi, "_varena_opaque_linear", None) is not None:
        return
    orig = bi.linear_batch_invariant

    def impl(input, weight, bias):
        return orig(input, weight, bias)

    def fake(input, weight, bias):
        return input.new_empty(tuple(input.shape[:-1]) + (weight.shape[0],))

    vllm_lib.define("varena_bi_linear(Tensor input, Tensor weight, Tensor? bias) -> Tensor")
    vllm_lib.impl("varena_bi_linear", impl, dispatch_key=current_platform.dispatch_key)
    vllm_lib._register_fake("varena_bi_linear", fake)
    op = torch.ops.vllm.varena_bi_linear

    def linear_batch_invariant(input, weight, bias=None):
        # the operator has no gradient formula: anything that trains through a vLLM layer gets the stock function
        if torch.is_grad_enabled() and (
                input.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)):
            return orig(input, weight, bias)
        return op(input, weight, bias)

    linear_batch_invariant._varena_opaque = True
    bi._varena_opaque_linear = linear_batch_invariant
    # Only the vLLM layers that call linear_batch_invariant by name are rerouted. bi.linear_batch_invariant itself is
    # left alone, so the aten::linear override that patches.py registers from it (and with it every training path)
    # stays on the stock function.
    import importlib
    for name in ("vllm.model_executor.layers.linear", "vllm.model_executor.layers.vocab_parallel_embedding",
                 "vllm.model_executor.layers.utils"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(mod, "linear_batch_invariant", None) is orig:
            mod.linear_batch_invariant = linear_batch_invariant


_installed = False


def install() -> None:
    global _installed
    if _installed or not enabled():
        return
    _installed = True
    os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    n = install_table()
    if compiled():
        install_opaque_linear()
    print(f"[varena] tuned matmul table: {n} shapes, "
          f"{'compilation kept (opaque linear)' if compiled() else 'vLLM default (compilation off)'}", flush=True)


def register() -> None:
    """vLLM general plugin entry point (`varena_mm`)."""
    install()
