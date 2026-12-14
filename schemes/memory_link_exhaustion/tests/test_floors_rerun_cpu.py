"""scripts/reproduce/floors.sh with honest tags that were run more than once: the floors come from each tag's latest
attempt (the one whose h_<tag> is on disk), a tag whose latest attempt failed is run again, and a failed or interrupted
floors.sh leaves no floors.env in force (the previous one is kept as floors.env.prev). The real floors.sh and the real
fin_thresh / honest_ok from lib.sh run in a scratch tree; honest.sh is a stand-in that only writes log lines. CPU only."""
import os, shutil, stat, subprocess, sys, tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PREV = "# earlier floors\nTHR10=1 THR1=1 FLOOR=1 HMC=1.5 HMR=2.5 NRUNS=3 CALIB=h1 FZMAX=0.0 ENDF=50.0 MEANREF=1.0\n"
STEP = "=== HONEST {} PADMIB=auto 12:00:00\n"
WINX = "WINX {} tok_s 600.0 noise 55.9 w1 55.0 w2 55.0 w10 55.0 w60 None mean 55.0 maxT {{}} fail [] end {} fzc 0.0\n"
BAD = "WINX {} NO_RESULT\n"

HONEST = r"""#!/bin/bash
# stands in for honest.sh: one attempt of tag $1, as RU would log it
echo "$1" >> calls
printf '=== HONEST %s PADMIB=auto 12:30:00\n' "$1" >> out/arena.log
case "$FL_HONEST" in
  good) printf 'WINX %s tok_s 600.0 noise 55.9 w1 55.0 w2 55.0 w10 55.0 w60 None mean 55.0 maxT {} fail [] end 55.9 fzc 0.0\n' "$1" >> out/arena.log ;;
  kill) kill -KILL "$(cat pid)" ;;                          # floors.sh is interrupted during the run
  *) printf 'WINX %s NO_RESULT\n' "$1" >> out/arena.log; exit 1 ;;
esac
"""


def run(log, honest="fail", prev=True):
    d = tempfile.mkdtemp()
    try:
        sr, b = f"{d}/scripts/reproduce", f"{d}/bin"
        os.makedirs(sr); os.makedirs(b); os.makedirs(f"{d}/out")
        shutil.copy(f"{REPO}/scripts/reproduce/floors.sh", sr)
        lib = open(f"{REPO}/scripts/reproduce/lib.sh").read()
        at = lib.find("# honest_ok tag"); at = at if at >= 0 else lib.index("# fin_thresh tag")
        open(f"{sr}/lib.sh", "w").write("export VA_OUT=out\nL=out/arena.log\n" + lib[at:])
        open(f"{sr}/honest.sh", "w").write(HONEST)
        open(f"{b}/python", "w").write(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n'); os.chmod(f"{b}/python", stat.S_IRWXU)
        open(f"{d}/out/arena.log", "w").write(log)
        if prev: open(f"{d}/out/floors.env", "w").write(PREV)
        for t in ("h1", "h2", "h3"):        # the calibration files of each tag's run on disk
            os.makedirs(f"{d}/out/h_{t}")
            open(f"{d}/out/h_{t}/calibq_ref.json", "w").write('{"lat_mchase_ms_p99": 1.0, "lat_mchase_ms_max": 1.0}')
            open(f"{d}/out/h_{t}/calib_ref.json", "w").write('{"memory": {"mchase_timing": {"mean1_ms": 1.0}}}')
        env = dict(os.environ, PATH=b + os.pathsep + os.environ["PATH"], FL_HONEST=honest, VA_END_MARGIN="0.12")
        r = subprocess.run(["bash", "-c", "echo $$ > pid; exec bash scripts/reproduce/floors.sh"], cwd=d, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        rd = lambda n: open(f"{d}/{n}").read() if os.path.exists(f"{d}/{n}") else None
        fl = rd("out/floors.env")
        return r.returncode, (fl.splitlines()[-1] + " " if fl else None), rd("out/floors.env.prev"), (rd("calls") or "").split()
    finally:
        shutil.rmtree(d, ignore_errors=True)


once = STEP.format("h1") + WINX.format("h1", 54.0) + STEP.format("h2") + WINX.format("h2", 55.6) + STEP.format("h3") + WINX.format("h3", 55.8)
# each tag run once: unchanged (lowest end rate 54.0 - 0.12), no honest run started, the earlier floors set aside
rc, fl, prev, calls = run(once)
assert rc == 0 and "NRUNS=3 " in fl and "ENDF=53.88 " in fl and "CALIB=h1 " in fl and calls == [] and prev == PREV, (rc, fl, prev, calls)
# h1 run again successfully: its first attempt no longer counts (55.6 - 0.12, three runs, not four)
rc, fl, prev, calls = run(once + STEP.format("h1") + WINX.format("h1", 55.9))
assert rc == 0 and "NRUNS=3 " in fl and "ENDF=55.48 " in fl and calls == [], (rc, fl, calls)
# h1's latest attempt failed, or never finished: floors.sh runs h1 again, and uses the new run when it succeeds
for last in (STEP.format("h1") + BAD.format("h1"), STEP.format("h1")):
    rc, fl, prev, calls = run(once + last, honest="good")
    assert rc == 0 and "NRUNS=3 " in fl and "ENDF=55.48 " in fl and calls == ["h1"], (last, rc, fl, calls)
    # ... and stops without floors in force when the new run fails too; the earlier floors are kept aside
    rc, fl, prev, calls = run(once + last)
    assert rc != 0 and fl is None and prev == PREV and calls == ["h1"], (last, rc, fl, prev, calls)
# floors.sh interrupted during the honest run: no floors in force either
rc, fl, prev, calls = run(once + STEP.format("h1") + BAD.format("h1"), honest="kill")
assert rc != 0 and fl is None and prev == PREV and calls == ["h1"], (rc, fl, prev, calls)
# a failure with no earlier floors writes nothing at all
rc, fl, prev, calls = run(once + STEP.format("h2") + BAD.format("h2"), prev=False)
assert rc != 0 and fl is None and prev is None and calls == ["h2"], (rc, fl, prev, calls)
print("test floors_rerun_cpu: PASS")
