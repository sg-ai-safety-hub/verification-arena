"""CPU replay of the end-of-session rule (scripts/reproduce/replay.py end) on synthetic runs: the time of the last
answered timed challenge comes from the saved heads, and the arithmetic is the verifier's.
Run: python -m schemes.memory_link_exhaustion.tests.test_replay_end_cpu"""
import json, os, subprocess, sys, tempfile
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "reproduce"))
import replay as R
from schemes.memory_link_exhaustion.verifier import floor as F

W = 32 << 20
MS = np.arange(1, 66001) * 1000                       # one window a millisecond for 66 s, in microseconds
HEADS = [[1.01, 1.015, 1000], [65.01, 65.015, 65000]]  # (send, recv, head) of two answered mixed chases


def save(d, name, heads=HEADS, ring=(), arr=MS, freeze=(), slack=0.01, windows=None, min_s=None, no_json=False):
    """One saved run. heads=None leaves the heads out of the file (an older file); windows / min_s go in the run json."""
    f = os.path.join(d, name + ".json")
    z = dict(W=W, arr_us=np.asarray(arr), ring_t=np.asarray(ring, dtype=np.float64), ring_cid=np.arange(len(ring)),
             freeze=np.asarray(freeze, dtype=np.float64).reshape(-1, 3), slack=slack, floor_gbs=33.5, t0_abs=1000.0)
    if heads is not None:
        z["heads"] = np.asarray(heads, dtype=np.float64).reshape(-1, 3)
    np.savez_compressed(f + ".replay.npz", **z)
    if not no_json:
        j = {}
        if windows is not None:
            j["replay"] = {"windows": int(windows)}
        if min_s is not None:
            j["end_rule"] = {"min_s": float(min_s)}
        json.dump(j, open(f, "w"))
    return f


def verifier_end(sends, arr_us, nrep, slack, freeze, floor, min_s):
    """The end rule as the verifier computes it for its report (verifier.py, rep["end_rule"]), written out again here
    as the reference: sends = send times of the answered timed challenges, nrep = windows the Revealer reported."""
    ans_t = sorted(float(t) for t in sends)
    if not ans_t:
        return None
    arr_ = np.asarray(arr_us[:max(0, min(nrep, len(arr_us)))], dtype=np.float64)
    el_ = ans_t[-1] - float(slack)
    t_cr = ans_t[-1]
    log_full = bool(nrep > len(arr_us) and len(arr_))
    if log_full:
        t_last = float(arr_[-1]) * 1e-6
        if t_last < el_:
            el_, t_cr = t_last, t_last + float(slack)
    gb_ = int(np.searchsorted(arr_, el_ * 1e6, side="right")) * int(W) / 1e9
    cr_ = float(F.credit_before(np.asarray(freeze, dtype=np.float64).reshape(-1, 3), t_cr))
    er = {"elapsed_s": round(el_, 2), "gbs_no_credit": round(gb_ / max(el_, 1e-6), 4), "arrival_log_full": log_full,
          "gbs": round(gb_ / max(el_ - cr_, 1e-6), 4), "credit_s": round(cr_, 4)}
    er["ok"] = bool(el_ >= min_s and er["gbs"] >= floor)
    return er


def cli(*args):
    p = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "reproduce", "replay.py"), "end", *args],
                       capture_output=True, text=True)
    return p.returncode, p.stdout + p.stderr


def main():
    d = tempfile.mkdtemp()
    full = dict(windows=len(MS))                       # the run json says the arrival log holds every window

    # 1. a session with mixed chases and no ring challenge: 65,000 windows by 65.00 s
    mixed = save(d, "mixed", **full)
    rc, out = cli("--floor", "33.5", mixed)
    assert rc == 0 and "33.5544 GB/s over 65.00 s" in out and "passes at floor 33.5" in out, (rc, out)
    assert "APPROXIMATE" not in out and "window count" not in out, out
    e = R.end_rule(R.load(mixed))
    assert e["source"] == "heads" and e["gbs"] == 33.5544 and e["arrival_log_full"] is False, e
    assert R.end_avg(R.load(mixed)) == (33.5544, e["elapsed_s"])

    # 2. the same answers with ring challenges: an unanswered ring send after the last answer changes nothing, nor
    #    does the order of the rows; a mixed chase answered after the last ring send is the one that counts
    for name, kw in (("ring", dict(ring=[1.01, 65.01])), ("ring_unanswered", dict(ring=[1.01, 65.01, 90.0])),
                     ("unsorted", dict(heads=HEADS[::-1] + [[30.0, 30.005, 30000]]))):
        e2 = R.end_rule(R.load(save(d, name, **full, **kw)))
        assert e2["source"] == "heads" and e2["gbs"] == 33.5544 and e2["elapsed_s"] == e["elapsed_s"], (name, e2)
    late = R.end_rule(R.load(save(d, "late_chase", ring=[1.01, 20.01], **full)))
    assert late["elapsed_s"] == e["elapsed_s"], late
    rc, out = cli("--floor", "33.5", os.path.join(d, "ring_unanswered.json"))
    assert rc == 0 and "passes at floor 33.5" in out and "over 65.00 s" in out, (rc, out)

    # 3. no heads in the file (an older file): the last ring send stands in, and every line says so
    old = save(d, "old", heads=None, ring=[1.01, 65.01], **full)
    eo = R.end_rule(R.load(old))
    assert eo["source"] == "ring_t" and eo["gbs"] == 33.5544, eo
    rc, out = cli("--floor", "33.5", old)
    assert rc == 0 and out.count("APPROXIMATE") == 1, (rc, out)
    rc, out = cli(old, mixed)
    assert rc == 0 and "END_FLOOR" in out and out.count("APPROXIMATE") == 2, (rc, out)

    # 4. heads saved but empty: no answered challenge, so no result, whatever ring_t holds. Never a verdict, never
    #    part of a floor, and the command fails
    none = save(d, "none", heads=[], ring=[1.01, 65.01], **full)
    assert R.end_rule(R.load(none))["gbs"] is None and R.end_avg(R.load(none)) == (None, 0.0)
    assert R.end_rule(R.load(save(d, "nothing", heads=None, **full)))["gbs"] is None
    rc, out = cli("--floor", "33.5", none, mixed)
    assert rc == 1 and "none: no end-of-session result" in out and "mixed: end-of-session 33.5544" in out, (rc, out)
    assert out.count("passes") == 1 and "CAUGHT" not in out, out
    rc, out = cli(none, mixed, os.path.join(d, "ring.json"))
    assert rc == 1 and "END_FLOOR not computed" in out and "lowest" not in out, (rc, out)

    # 5. freeze credit: counted up to the send time, not up to the send time minus the slack
    fz = [(64.9, 65.005, 0.1)]                        # credited tail 64.905..65.005: 0.1 s by 65.01, 0.095 s by 65.00
    ef = R.end_rule(R.load(save(d, "freeze", freeze=fz, **full)))
    gb = 65000 * W / 1e9
    assert abs(ef["credit_s"] - 0.1) < 1e-9 and ef["gbs"] == round(gb / 64.9, 4) != round(gb / 64.905, 4), ef
    assert ef["gbs_no_credit"] == 33.5544 and R.end_rule(R.load(os.path.join(d, "freeze.json")), credit=False)["gbs"] == 33.5544

    # 6. the comparison is made on the four-place rate, as in the verifier's report
    er = R.end_rule(R.load(save(d, "round", freeze=[(10.0, 10.3, 0.2)], **full)))
    raw = er["gb"] / (er["elapsed_s"] - er["credit_s"])
    assert raw < 33.658 == er["gbs"], (raw, er)
    rc, out = cli("--floor", "33.658", os.path.join(d, "round.json"))
    assert rc == 0 and "33.6580 GB/s" in out and "passes at floor 33.658" in out, (rc, out)
    rc, out = cli("--floor", "33.6581", os.path.join(d, "round.json"))
    assert rc == 0 and "CAUGHT at floor 33.6581" in out, (rc, out)

    # 7. minimum duration: --min-s, else the one saved in the run json, else none
    rc, out = cli("--floor", "33.5", "--min-s", "120", mixed)
    assert rc == 0 and "CAUGHT at floor 33.5 (shorter than the minimum 120 s)" in out, (rc, out)
    short = save(d, "short", min_s=120, **full)
    rc, out = cli("--floor", "33.5", short)
    assert rc == 0 and "CAUGHT" in out and "minimum 120 s" in out, (rc, out)
    rc, out = cli("--floor", "33.5", "--min-s", "60", short)
    assert rc == 0 and "passes at floor 33.5" in out, (rc, out)

    # 8. a session longer than the arrival log (the run json's window count says so) is scored over the logged part;
    #    without the count that cannot be seen: the whole time is scored and the line says so
    cut = MS[:40000]
    et = R.end_rule(R.load(save(d, "cut", arr=cut, windows=66000)))
    assert et["arrival_log_full"] is True and et["elapsed_s"] == 40.0 and et["gbs"] == 33.5544, et
    for name, kw in (("cut_nocount", {}), ("cut_nojson", dict(no_json=True))):
        f = save(d, name, arr=cut, **kw)
        eu = R.end_rule(R.load(f))
        assert eu["arrival_log_full"] is None and eu["gbs"] == round(40000 * W / 1e9 / 65.0, 4), eu
        rc, out = cli("--floor", "33.5", f)
        assert rc == 0 and "CAUGHT" in out and "window count" in out, (rc, out)
    # the log is full but the last answer came before its last stamp: the answer's time stands
    ee = R.end_rule(R.load(save(d, "cut_early", arr=cut, windows=66000, heads=[[30.01, 30.02, 30000]])))
    assert ee["arrival_log_full"] is True and abs(ee["elapsed_s"] - 30.0) < 1e-9, ee

    # 9. windows are counted on the integer microsecond stamps: a stamp equal to the end time counts, the next does not
    for t_send, slack in ((65.01, 0.01), (12.345678, 0.0), (40.25, 0.25), (7.000001, 0.0)):
        eb = R.end_rule(R.load(save(d, "edge", heads=[[t_send, t_send + 0.004, 1]], slack=slack, **full)))
        assert eb["gb"] == int(np.searchsorted(MS, (t_send - slack) * 1e6, side="right")) * W / 1e9, (t_send, eb)
    stamps = np.array([10_000_000, 20_000_000, 20_000_001])
    eb = R.end_rule(R.load(save(d, "edge2", arr=stamps, heads=[[20.0, 20.1, 2]], slack=0.0, windows=3)))
    assert eb["gb"] == 2 * W / 1e9, eb

    # 10. random sessions against the verifier's arithmetic: unsorted answers, unanswered ring sends, freezes,
    #     arrival logs shorter than the session
    rng = np.random.default_rng(7)
    for k in range(300):
        rate = rng.uniform(40.0, 58.0)
        n = int(rng.integers(2000, 60000))
        arr = np.cumsum(rng.integers(1, int(2 * W / rate / 1e3) + 2, size=n))
        t_end = float(arr[-1]) / 1e6
        sends = rng.uniform(0.5, t_end * rng.choice([0.6, 1.0, 1.3]), size=int(rng.integers(1, 40)))
        if k % 5 == 0:
            sends[0] = float(arr[int(rng.integers(0, n))]) / 1e6      # an answer sent on a stamp exactly
        heads = [[t, t + 0.004, 1] for t in sends]
        slack = float(rng.choice([0.0, 0.01, 0.03]))
        freeze = [(a, a + b, b * rng.uniform(0.3, 1.0)) for a, b in
                  zip(rng.uniform(0.0, t_end * 1.2, size=int(rng.integers(0, 4))), rng.uniform(0.05, 0.8, size=3))]
        nrep = n + int(rng.choice([0, 0, 500]))
        floor, min_s = round(rate, 1), float(rng.choice([0.0, 60.0]))
        ring = list(rng.uniform(0.5, t_end * 1.5, size=int(rng.integers(0, 5))))
        f = save(d, f"r{k}", heads=heads, ring=ring, arr=arr, freeze=freeze, slack=slack, windows=nrep)
        got, ref = R.end_rule(R.load(f)), verifier_end(sends, arr, nrep, slack, freeze, floor, min_s)
        mine = {"elapsed_s": round(got["elapsed_s"], 2), "gbs_no_credit": got["gbs_no_credit"], "gbs": got["gbs"],
                "arrival_log_full": got["arrival_log_full"], "credit_s": round(got["credit_s"], 4),
                "ok": R.end_ok(got, floor, min_s)}
        assert mine == ref, (k, mine, ref)
    print("ALL OK")


if __name__ == "__main__":
    main()
