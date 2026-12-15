# Renting a GPU for VerificationArena

## Before you rent

- **CPU tests** run locally with `bash scripts/reproduce/cpu_tests.sh`. No rental needed.
- **To check inference**, run the stock baseline and one honest session. Look for
  300/300 identical outputs, a healthy verifier and a saved replay. On a fresh checkout,
  `honest.sh` first runs a pad probe to size GPU memory. Honest sessions don't enforce
  calibrated link rules.
- **To reproduce the published results**, follow [What you need](../../docs/REPRODUCE.md#what-you-need).
  Look for one H200 (NVL or SXM), PCIe Gen5 x16 at every hop, at least 256 GB of host RAM and
  200 GB of disk. Other hardware can be useful for development. Report any changes to the setup.

**Check isolation before running the scripts.** Use an environment where all visible GPU jobs and
Arena shared-memory files belong to this run. [check_host.sh](check_host.sh) and [lib.sh](lib.sh)
can terminate other visible GPU processes and remove shared-memory files. If your measurements
depend on exclusive access to the physical host, confirm that separately with the provider.

## Before downloading the weights

Run these checks from the repository root if the image already has CUDA-enabled PyTorch.

```bash
nvidia-smi --query-gpu=name,memory.free,pcie.link.gen.max,pcie.link.width.max --format=csv
df -h /dev/shm . /root
cat /sys/fs/cgroup/memory.max  # cgroup v2, if exposed
python scripts/reproduce/linkbench.py --quick
```

Check the container's RAM limit and free disk where the model and results will go. Leave room
in `/dev/shm` beyond the 64 GiB noise pool. A low `RAW_H2D_32MIB` result can save you a 64 GB
download if you need the reference bandwidth of about 55 GB/s or more.

## On a new allocation

1. Follow [On a box](../../docs/REPRODUCE.md#on-a-box).
   Use a fresh relative `VA_OUT` for each allocation and workload. `run_all.sh` can reuse a
   previous host check. If the checkout contains old results, set `FORCE_PAD=1` for the first
   `honest.sh` invocation only. It can otherwise reuse a pad measurement from another folder.
2. Check the GPU declaration. The verifier defaults to H200 NVL. An SXM launcher can pass
   `--gpu-model H200_SXM --gpu-capacity-bytes <bytes>` on each verifier invocation. Supply the
   capacity established independently for that configuration. The model name alone isn't enough.
3. For reproduction, run [check_host.sh](check_host.sh) after setup. Check every PCIe hop,
   the raw rate and `NOISE_PATH OK`. A fast raw link can still fail under routed traffic.
   To check twice, set `NOISE_RUNS=2` and confirm both rates appear in the output.
   If topology is hidden, record that limitation.
   For intermittent stalls, record NUMA placement and balancing where visible
   (see [issue #4](https://github.com/sg-ai-safety-hub/verification-arena/issues/4)).
4. If the next engine reports too little free GPU memory, check whether the previous engine
   released its memory before changing any workload settings.
5. Keep the baselines, three honest calibrations, idle control and comparisons on the same
   allocation. If a job restarts on another host, requalify and recalibrate there.

## Provider examples

**Vast.ai.** This [read-only search](https://docs.vast.ai/cli/reference/search-offers) includes
250 GiB of storage in the quote. Adjust the example for your hardware and disk needs.

```bash
vastai search offers 'gpu_name=H200_NVL num_gpus=1 rented=false rentable=true' --type on-demand --storage 250 --raw
```

`num_gpus=1` can be one GPU on a larger machine. Add `gpu_frac=1` to look for all the advertised
GPUs and compare `cpu_cores_effective` with `cpu_cores`. Neither check proves physical host
exclusivity. Budget for storage and data transfer.
Track machine IDs privately to distinguish repeat rentals from new hosts.

**Modal.** One way to limit GPU time is to stage the model and dataset on a CPU worker with
a shared volume, then run the GPU stages in one function. Allow for [preemption](https://modal.com/docs/guide/preemption)
and save checkpoints between stages. If the container hides PCIe topology, you may need to
adapt the launcher to run without NUMA pinning. You can still check inference, but you cannot
confirm the reference link configuration from inside that container.

## Finishing up

Copy out the reports, logs, calibration files and `*.replay.npz` arrays before releasing the rental.
Afterward, confirm that GPU billing has stopped and check for storage you are still paying for.
