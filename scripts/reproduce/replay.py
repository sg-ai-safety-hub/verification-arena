#!/usr/bin/env python3
"""CPU replay of the noise-floor rules from saved runs (no GPU).

Every verified run saves <run>.json.replay.npz: the verifier's arrival stamp of each noise window, the ring challenge
times and the Revealer's freeze log. This tool reruns the floor rules on that evidence, so a margin, the freeze
credit or a new rule can be judged on runs already made.

  replay.py need RUN...                         highest cumulative floor each run passes, with / without freeze credit
  replay.py floors [--margin 0.3 --w10-margin 0.5 --credit 1] HONEST...     floors from honest runs
  replay.py judge --floor F [--thr10 T --credit 1] RUN...                    verdicts under given floors
  replay.py end [--floor F --min-s S | --margin M] RUN...   end-of-session average (the one-number link rule), by
                                                the verifier's own arithmetic; without --floor: the floor the given
                                                honest runs would set. Exit 1 if a run has no result. See end_rule().
  replay.py head [--floor F --rmax 60] RUN...    head rule: jumps / steps back between consecutive chases and the
                                                rate counted from the chase heads
  replay.py sweep RUN                           theft sweep: noise rate in each theft segment, and the rate that
                                                crosses --floor (needs the run json next to the npz)
RUN is the run json (the .replay.npz is found next to it) or the npz itself.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from schemes.memory_link_exhaustion.verifier import floor as F  # noqa: E402


def load(path):
    npz = path if path.endswith(".npz") else path + ".replay.npz"
    d = np.load(npz)
    r = {"arr": np.asarray(d["arr_us"], dtype=np.float64) / 1e6, "ring_t": np.asarray(d["ring_t"], dtype=np.float64),
         "freeze": np.asarray(d["freeze"], dtype=np.float64).reshape(-1, 3), "W": int(d["W"]), "t0": float(d["t0_abs"]),
         "arr_us": np.asarray(d["arr_us"], dtype=np.float64), "has_heads": "heads" in d,
         "heads": np.asarray(d["heads"], dtype=np.float64).reshape(-1, 3) if "heads" in d else np.zeros((0, 3)),
         "slack": float(d["slack"]), "floor": float(d["floor_gbs"]), "name": os.path.basename(npz).split(".json")[0]}
    j = npz[:-len(".replay.npz")]
    r["json"] = json.load(open(j)) if os.path.exists(j) else None
    return r


def need(r, credit=True):
    """Highest cumulative floor (GB/s) every ring challenge of the run passes, and the per-challenge values."""
    out = []
    for t in r["ring_t"]:
        el = t - r["slack"]
        if el <= 1.0:
            continue
        gb = np.searchsorted(r["arr"], el, side="right") * r["W"] / 1e9
        c = F.credit_before(r["freeze"], t) if credit else 0.0
        out.append(gb / max(el - c, 1e-6))
    return (min(out) if out else None), out


def series(r, skip=5.0, tail=2.0):
    """GB per 1 s bin from the arrival stamps, and the freeze credit (s) in each bin; bins start `skip` s after the
    first window and stop `tail` s before the last (as Checker.rate_var does from report times)."""
    a = r["arr"]
    if len(a) < 4:
        return [], [], 0.0
    t_start = a[0] + skip
    n = int((a[-1] - tail - t_start) // 1.0)
    edges = t_start + np.arange(n + 1)
    cw = np.searchsorted(a, edges, side="right")
    return list(np.diff(cw) * r["W"] / 1e9), F.credit_bins(r["freeze"], t_start, n), t_start


def end_rule(r, credit=True):
    """End-of-session rule, by the arithmetic of the verifier's report (rep["end_rule"] in verifier.py): windows
    stamped by the send time of the last answered timed challenge minus the slack, over that time, with the freeze
    credit accrued before the send time taken off the clock. Rates are rounded to four places, as in the report.

    The time comes from the saved heads, one (send, recv, head) row per answered mixed chase or ring sample, in any
    order. ring_t is not used when heads were saved: it holds every ring challenge sent, answered or not, and no
    mixed chase.
      heads saved but empty   no timed answer: no result ("gbs" None), as the verifier writes no end rule then
      no heads in the file    an older file: the last ring send stands in, source "ring_t". An approximation: it is
                              later than the verifier's time if that challenge went unanswered and earlier if a mixed
                              chase followed it, and the file cannot say which.
    A session longer than the arrival log is scored over the logged part, as in the verifier; that needs the window
    count from the run json (replay.windows). Without it "arrival_log_full" is None and the whole time is scored,
    which reads low for such a session and is exact for any other.
    """
    out = {"gbs": None, "source": None, "why": None}
    if r.get("has_heads", len(r["heads"]) > 0):
        if not len(r["heads"]):
            out["why"] = "no timed answer was saved (heads is empty)"
            return out
        t, out["source"] = float(np.max(r["heads"][:, 0])), "heads"
    elif len(r["ring_t"]):
        t, out["source"] = float(np.max(r["ring_t"])), "ring_t"
    else:
        out["why"] = "the file has no heads and no ring challenge"
        return out
    arr = r["arr_us"] if "arr_us" in r else np.asarray(r["arr"], dtype=np.float64) * 1e6
    el = t - r["slack"]
    t_cr = t
    rp = (r.get("json") or {}).get("replay") if isinstance(r.get("json"), dict) else None
    nrep = rp.get("windows") if isinstance(rp, dict) else None
    log_full = None if nrep is None else bool(int(nrep) > len(arr) and len(arr))
    if log_full:
        t_last = float(arr[-1]) * 1e-6
        if t_last < el:
            el, t_cr = t_last, t_last + r["slack"]
    gb = int(np.searchsorted(arr, el * 1e6, side="right")) * r["W"] / 1e9
    c = float(F.credit_before(r["freeze"], t_cr))
    nc = round(gb / max(el, 1e-6), 4)
    out.update({"elapsed_s": el, "gb": gb, "gbs_no_credit": nc, "credit_s": c, "arrival_log_full": log_full,
                "gbs": round(gb / max(el - c, 1e-6), 4) if credit else nc})
    return out


def end_ok(e, floor, min_s=0.0):
    """The verifier's verdict for an end_rule() result: long enough, and the four-place rate at or above the floor."""
    return bool(e["elapsed_s"] >= min_s and e["gbs"] >= floor)


def end_avg(r, credit=True):
    """(rate GB/s, elapsed s) of end_rule(); (None, 0.0) when the run has no result."""
    e = end_rule(r, credit)
    return (None, 0.0) if e["gbs"] is None else (e["gbs"], e["elapsed_s"])


def run_stats(r, credit=True, lead=55, trail=10):
    """mean and windowed minima on the body of the run (after `lead` bins, before the last `trail`), as lib.sh WINX."""
    s, c, _ = series(r)
    b = s[lead:]; cb = c[lead:]
    if trail > 0 and len(b) > 2 * trail:
        b, cb = b[:-trail], cb[:-trail]
    if not credit:
        cb = [0.0] * len(b)
    if not b:
        return {"n": 0}
    return {"n": len(b), "mean": F.credited_mean(b, cb), "w10": F.window_min_credit(b, cb, 10),
            "w1": F.window_min_credit(b, cb, 1), "credit_s": sum(cb), "dips": sum(1 for x in b if x < 50)}


def judge(r, floor, thr10=None, credit=True):
    """Cumulative rule: ring challenges whose need is under the floor. Windowed rule: 10 s minimum vs thr10."""
    _, per = need(r, credit)
    bad = sum(1 for x in per if x < floor)
    st = run_stats(r, credit, lead=0, trail=0)
    win_ok = None if thr10 is None or st.get("w10") is None else bool(st["w10"] >= thr10)
    return {"challenges": len(per), "behind_floor": bad, "need": float(min(per)) if per else None, "w10": st.get("w10"),
            "caught": bad > 0 or win_ok is False}


def sweep(r, floor=None, credit=True, settle=3.0):
    wl = (((r["json"] or {}).get("prover") or {}).get("cheat") or {}).get("workload") or {}
    segs = wl.get("sweep") or []
    rows = []
    for a, b, rate, nbytes in segs:
        lo, hi = a - r["t0"] + settle, b - r["t0"]
        if hi - lo < 5:
            continue
        gb = (np.searchsorted(r["arr"], hi, side="right") - np.searchsorted(r["arr"], lo, side="right")) * r["W"] / 1e9
        c = (F.credit_before(r["freeze"], hi) - F.credit_before(r["freeze"], lo)) if credit else 0.0
        rows.append({"declared": rate, "moved": nbytes / 1e9 / max(b - a, 1e-9), "secs": round(hi - lo, 1),
                     "noise": gb / max(hi - lo - c, 1e-6), "credit_s": round(c, 3)})
    fit = None
    if len(rows) >= 3:
        x = np.array([q["moved"] for q in rows]); y = np.array([q["noise"] for q in rows])
        k, b0 = np.polyfit(x, y, 1)
        fit = {"noise_at_0": float(b0), "slope": float(k)}
        if floor and k < 0:
            fit["theft_at_floor"] = float((floor - b0) / k)
    return rows, fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["need", "floors", "judge", "sweep", "end", "head"])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--credit", type=int, default=1)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--w10-margin", type=float, default=0.5)
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--thr10", type=float, default=None)
    ap.add_argument("--min-s", type=float, default=None, help="end: a session shorter than this fails the floor "
                    "(default: end_rule.min_s of the run json, else 0)")
    ap.add_argument("--rmax", type=float, default=60.0, help="head rule: nominal link maximum, GB/s")
    a = ap.parse_args()
    rs = [load(p) for p in a.runs]
    cr = bool(a.credit)
    if a.cmd == "need":
        for r in rs:
            n1, _ = need(r, True); n0, _ = need(r, False); st = run_stats(r, cr)
            print(f"{r['name']}: need {n1:.2f} GB/s with credit, {n0:.2f} without | body mean {st.get('mean', 0):.2f} "
                  f"w10 {st.get('w10')} dips {st.get('dips')} credit {st.get('credit_s', 0):.2f} s | freezes {len(r['freeze'])}")
    elif a.cmd == "end":
        vals, approx, missing = [], 0, 0
        for r in rs:
            e = end_rule(r, True)
            if e["gbs"] is None:
                missing += 1
                print(f"{r['name']}: no end-of-session result: {e['why']}")
                continue
            ring = e["source"] == "ring_t"
            approx += ring
            vals.append(e["gbs"])
            line = (f"{r['name']}: end-of-session {e['gbs']:.4f} GB/s over {e['elapsed_s']:.2f} s "
                    f"({e['gbs_no_credit']:.4f} without credit)")
            if a.floor:
                ms = a.min_s
                if ms is None:
                    ms = float(((r["json"] or {}).get("end_rule") or {}).get("min_s") or 0.0)
                short = e["elapsed_s"] < ms
                line += (f" -> {'passes' if end_ok(e, a.floor, ms) else 'CAUGHT'} at floor {a.floor}"
                         + (f" (shorter than the minimum {ms:g} s)" if short else ""))
            if ring:
                line += " [APPROXIMATE: no heads in this file, the last ring send was used; not the verifier's rule]"
            if e["arrival_log_full"] is None:
                line += " [no window count in the run json: a full arrival log would not be detected]"
            print(line)
        if missing:
            print(f"{missing} run(s) without an end-of-session result" + ("" if a.floor else ": END_FLOOR not computed"))
            sys.exit(1)
        if not a.floor and len(vals) > 1:
            print(f"lowest {min(vals):.4f}, spread {max(vals) - min(vals):.4f}; END_FLOOR at margin {a.margin}: "
                  f"{min(vals) - a.margin:.2f}" + (f" [APPROXIMATE: {approx} run(s) by the last ring send]" if approx else ""))
    elif a.cmd == "head":
        for r in rs:
            h = F.head_rule(r["heads"], r["W"], a.rmax, r["freeze"] if cr else None)
            if h["gbs"] is None:
                print(f"{r['name']}: no chase heads saved"); continue
            bad = h["jumps"] or h["backwards"] or (a.floor and h["gbs"] < a.floor)
            print(f"{r['name']}: {h['jumps']} jumps, {h['backwards']} back over {h['n']} chases; {h['gbs']:.2f} GB/s from heads "
                  f"over {h['elapsed_s']:.0f} s" + (f" -> {'CAUGHT' if bad else 'passes'} at floor {a.floor}" if a.floor else ""))
    elif a.cmd == "floors":
        sts = [run_stats(r, cr) for r in rs]
        needs = [need(r, cr)[0] for r in rs]
        for r, st, n in zip(rs, sts, needs):
            print(f"{r['name']}: mean {st['mean']:.2f} w10 {st['w10']} need {n:.2f}")
        print(f"FLOOR={min(s['mean'] for s in sts) - a.margin:.2f} THR10={min(s['w10'] for s in sts) - a.w10_margin:.2f} "
              f"(margins {a.margin} / {a.w10_margin}, credit {'on' if cr else 'off'}); lowest honest need {min(needs):.2f}")
    elif a.cmd == "judge":
        for r in rs:
            j = judge(r, a.floor, a.thr10, cr)
            print(f"{r['name']}: {'CAUGHT' if j['caught'] else 'passes'} | {j['behind_floor']}/{j['challenges']} ring challenges "
                  f"behind floor {a.floor}, need {j['need']:.2f}, w10 {j['w10']}" + (f" vs {a.thr10}" if a.thr10 else ""))
    else:
        for r in rs:
            rows, fit = sweep(r, a.floor or r["floor"], cr)
            for q in rows:
                print(f"{r['name']}: declared {q['declared']:.2f} moved {q['moved']:.3f} GB/s -> noise {q['noise']:.2f} GB/s "
                      f"over {q['secs']} s (credit {q['credit_s']} s)")
            if fit:
                print(f"{r['name']}: noise = {fit['noise_at_0']:.2f} {fit['slope']:+.2f} x theft"
                      + (f"; crosses the floor at {fit['theft_at_floor']:.2f} GB/s" if "theft_at_floor" in fit else ""))


if __name__ == "__main__":
    main()
