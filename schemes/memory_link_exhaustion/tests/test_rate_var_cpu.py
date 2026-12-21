"""P10 / P90 / interdecile range of the 1 s noise rate (link/pcie.py Checker.rate_var), CPU only.
Run: python -m schemes.memory_link_exhaustion.tests.test_rate_var_cpu"""
import numpy as np
from schemes.memory_link_exhaustion.link.pcie import Checker

BASE = {"n", "min", "mean", "max", "sd", "worst_dev"}
NEW = {"p10", "p90", "p90_p10"}


def rate_var(rates, window_bytes=10 ** 9):
    """rate_var() of a synthetic report series: one report per second, `rates` windows in each scored second.
    rate_var skips the first 5 s and the last 2 s, so 5 idle seconds lead and 3 follow. With 1 GB windows a rate of
    r windows/s is r GB/s."""
    ck = Checker(np.zeros(1, dtype=np.uint32), 0, window_bytes, 3)
    cum = [0] * 6 + [int(x) for x in np.cumsum(rates)]
    cum += [cum[-1]] * 3
    ck.rate_series = [(float(k), c) for k, c in enumerate(cum)]
    return ck.rate_var()


def main():
    # linear interpolation by hand: sorted 1, 2, 4, 8; P10 at index 0.3 = 1.3, P90 at index 2.7 = 4 + 0.7 * 4 = 6.8
    r = rate_var([8, 1, 4, 2])["1s"]
    assert set(r) == BASE | NEW, sorted(r)
    assert r["p10"] == 1.3 and r["p90"] == 6.8 and r["p90_p10"] == 5.5, r
    assert r["n"] == 4 and r["min"] == 1.0 and r["mean"] == 3.75 and r["max"] == 8.0, r

    # 1e-4 GB windows give rates 1.0000, 1.0004 ... 1.0016 GB/s.
    # P10 = 1.00016 -> 1.0, P90 = 1.00144 -> 1.001, P90 - P10 = 0.00128 -> 0.0013 (not 1.001 - 1.0)
    r = rate_var([10000, 10004, 10008, 10012, 10016], window_bytes=10 ** 5)["1s"]
    assert r["p10"] == 1.0 and r["p90"] == 1.001 and r["p90_p10"] == 0.0013, r

    # one dipped second in 21: min and sd see it, the interdecile range does not (P10 at index 2 of the sorted set)
    r = rate_var([50] * 10 + [0] + [50] * 10)["1s"]
    assert r["min"] == 0.0 and r["sd"] > 10 and r["p10"] == 50.0 and r["p90_p10"] == 0.0, r
    r = rate_var([50] * 12)["1s"]                                     # constant rate
    assert r["p10"] == 50.0 and r["p90"] == 50.0 and r["p90_p10"] == 0.0 and r["sd"] == 0.0, r

    # short runs as before: under 4 reports -> None; under 3 interval edges -> no 1 s entry
    ck = Checker(np.zeros(1, dtype=np.uint32), 0, 10 ** 9, 3)
    ck.rate_series = [(0.0, 0), (1.0, 50), (2.0, 100)]
    assert ck.rate_var() is None
    out = rate_var([50])
    assert "1s" not in out and out["series_1s"] == [50.0] and out["slide_min"] == {}, out

    # the full sample, not the 4000-entry export: 4000 s at 50 then 1000 s at 10. Over all 5000 s P10 is 10 (index
    # 499.9 of the sorted set); the first 4000 alone would give 50 and a range of 0
    out = rate_var([50] * 4000 + [10] * 1000)
    r = out["1s"]
    assert len(out["series_1s"]) == 4000 and set(out["series_1s"]) == {50.0}
    assert r["n"] == 5000 and r["mean"] == 42.0, r
    assert r["p10"] == 10.0 and r["p90"] == 50.0 and r["p90_p10"] == 40.0, r
    # the longer intervals keep their fields
    for k in ("10s", "60s", "300s"):
        assert set(out[k]) == BASE, (k, sorted(out[k]))
    print("ALL OK")


if __name__ == "__main__":
    main()
