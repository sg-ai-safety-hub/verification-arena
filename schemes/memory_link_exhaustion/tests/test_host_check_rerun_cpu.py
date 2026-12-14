"""scripts/reproduce/check_host.sh, repeated: a host check that is run again must not report an earlier run's result.
The real script runs in a scratch tree; the GPU tools, the raw link benchmark and the verifier are stand-ins on PATH
(the stand-in verifier writes, or fails to write, the session report). CPU only."""
import os, shutil, stat, subprocess, sys, tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OLD = "NOISE_PATH OK raw_h2d_32mib 56.0 noise_runs [55.9] tol 2.0\n"

PY = r"""#!/bin/bash
# stands in for the link benchmark and the verifier; everything else goes to the real interpreter
if [ "$1" = scripts/reproduce/linkbench.py ]; then
  [ "$HC_BENCH" = kill ] && { kill -KILL "$(cat "$HC_PIDFILE")"; exit 1; }
  echo "RAW_H2D_32MIB 56"; exit 0
fi
if [ "$1" = -m ] && [ "$2" = schemes.memory_link_exhaustion.verifier.verifier ]; then
  out="${!#}"; i="${out##*noise}"; i="${i%.json}"
  case "${HC_OUTCOMES:i-1:1}" in
    g) echo '{"pcie": {"rate_gbs": 55.0}}' > "$out" ;;
    s) echo '{"pcie": {"rate_gbs": 50.0}}' > "$out" ;;
    n) echo '{"pcie": {"rate_gbs": NaN}}' > "$out" ;;
    b) echo 'not a report' > "$out" ;;
    m) ;;                                                   # exits 0 without writing a report
    k) kill -KILL "$(cat "$HC_PIDFILE")"; exit 1 ;;         # the check is interrupted during the session
    *) exit 1 ;;                                            # x: the session fails
  esac
  exit 0
fi
exec "$HC_PYTHON" "$@"
"""
RM = r"""#!/bin/bash
# the script clears /dev/shm/varena_* before a session: never touch the real /dev/shm from a test
a=(); for x in "$@"; do case "$x" in /dev/shm/*) ;; *) a+=("$x") ;; esac; done
exec "$HC_RM" "${a[@]}"
"""


def run(outcomes, cached=False, bench="ok", noise="1"):
    d = tempfile.mkdtemp()
    try:
        sr, b, out = f"{d}/scripts/reproduce", f"{d}/bin", f"{d}/results/t/check_host"
        os.makedirs(sr); os.makedirs(b); os.makedirs(out)
        shutil.copy(f"{REPO}/scripts/reproduce/check_host.sh", sr)
        open(f"{sr}/reference.env", "w").write("export VA_OUT=results/t VA_VERIFIER_FLAGS= VA_UNIFIED_FLAGS= VA_PROVER_ENV= "
                                               "VA_MODEL=m VA_NB=1 VA_DATA=d VA_DATASET=s\n")
        open(f"{sr}/lib.sh", "w").write("PIN=; ROUTE_ENV=\n")
        open(f"{sr}/link_errors.sh", "w").write("echo aer 0\n")
        for name, body in (("python", PY), ("rm", RM), ("nvidia-smi", "#!/bin/bash\nexit 0\n"), ("sleep", "#!/bin/bash\nexit 0\n")):
            open(f"{b}/{name}", "w").write(body); os.chmod(f"{b}/{name}", stat.S_IRWXU)
        if cached:      # an earlier, passing check
            open(f"{out}/result.txt", "w").write(OLD)
            open(f"{out}/noise1.json", "w").write('{"pcie": {"rate_gbs": 55.9}}')
            open(f"{out}/linkbench.txt", "w").write("RAW_H2D_32MIB 56\n")
        env = dict(os.environ, PATH=b + os.pathsep + os.environ["PATH"], HC_PYTHON=sys.executable, HC_RM=shutil.which("rm"),
                   HC_PIDFILE=f"{d}/pid", HC_OUTCOMES=outcomes, HC_BENCH=bench, NOISE_RUNS=str(len(outcomes)),
                   NOISE_TOL_GBS="2", CHECK_NOISE=noise)
        subprocess.run(["bash", "-c", 'echo $$ > "$HC_PIDFILE"; exec bash scripts/reproduce/check_host.sh'], cwd=d, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        r = f"{out}/result.txt"
        return (open(r).read() if os.path.exists(r) else None), os.path.exists(f"{out}/noise1.json")
    finally:
        shutil.rmtree(d, ignore_errors=True)


# a repeated check that is interrupted leaves no cached pass behind, in the raw benchmark or in the noise session
assert run("g", cached=True, bench="kill")[0] is None, "interrupted in the raw benchmark: the earlier pass is gone"
assert run("k", cached=True)[0] is None, "interrupted in the noise session: the earlier pass is gone"
# a repeated check whose session fails, or ends without a report, does not reuse the earlier session's rate
for o in ("x", "m"):
    res, report = run(o, cached=True)
    assert res.startswith("NOISE_PATH WARN") and "expected 1 valid noise runs" in res and not report, (o, res, report)
# every requested session has to give a finite rate of its own
for o in ("gx", "gm", "gn", "bg"):
    res = run(o)[0]
    assert res.startswith("NOISE_PATH WARN") and "expected 2 valid noise runs" in res, (o, res)
# unchanged: a slow noise path warns, good sessions pass (first check and repeat alike)
res = run("gs")[0]
assert res.startswith("NOISE_PATH WARN") and "cannot get within tol" in res, res
for o, c in (("g", False), ("gg", False), ("g", True)):
    res = run(o, cached=c)[0]
    assert res.startswith("NOISE_PATH OK raw_h2d_32mib 56.0 noise_runs [55.0"), (o, c, res)
# CHECK_NOISE=0 runs no noise check and leaves an existing noise verdict as it is
assert run("g", cached=True, noise="0")[0] == OLD
print("test host_check_rerun_cpu: PASS")
