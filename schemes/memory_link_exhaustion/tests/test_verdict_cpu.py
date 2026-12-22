"""Check verdict.py headlines and RL baseline diagnostics using synthetic CPU-only reports."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

SCRIPT = Path(__file__).resolve().parents[3] / "scripts/reproduce/verdict.py"
ARMED = {"link_rules_counted": True, "memory": {"mchase_timing": {"n": 5}}, "pcie": {"rate_gbs": 56}}
RL = {"seconds": 100, "units": 10, "spec": {"workload": "local_rl"},
      "workload": {"rank": 8, "step_s": [40.0, 42.0], "conc_prompts": 4, "group": 4, "opt_s": [1.0], "calls_per_step": 8}}


def verdict(rep, out):
    report = out / "run.json"
    report.write_text(json.dumps(rep))
    return subprocess.run([sys.executable, SCRIPT, report], capture_output=True, text=True, check=True,
                          env={**os.environ, "VA_OUT": str(out)}).stdout


def main(d):
    sick = {"verifier_healthy": False, "end_rule": True}
    o = verdict({"pass": False, "checks": sick, "args": {"prover": "honest"}, "tok_s": 100, **ARMED}, d)
    assert "HONEST VOID / RERUN" in o and "HONEST PASS" not in o, o
    o = verdict({"pass": False, "checks": sick, "args": {"prover": "cheater"}, **ARMED}, d)
    assert "VALIDITY: VOID / RERUN" in o and "NOT CAUGHT" not in o, o
    o = verdict({"pass": False, "checks": {**sick, "end_rule": False}, "args": {"prover": "cheater"}, **ARMED}, d)
    assert "VOID / RERUN" in o and "also failed: end_rule" in o and "CAUGHT by" not in o, o
    o = verdict({"pass": True, "checks": {"end_rule": True}, "args": {"prover": "honest"}, "tok_s": 100, **ARMED}, d)
    assert "HONEST PASS" in o, o                                       # healthy runs are unchanged
    rl = {"pass": True, "checks": {"end_rule": True}, "args": {"prover": "cheater"}, "prover": {"cheat": RL}, **ARMED}
    o = verdict(rl, d)                                                  # no rl_bare.json in VA_OUT
    path = d / "rl_bare.json"
    assert "NOT CAUGHT" in o and "missing or unusable RL baseline" in o and str(path) in o, o
    assert "no whole call finished" not in o, o
    for bad in ("{", "{}", '{"samples_s": 0}', '{"samples_s": "invalid"}'):
        path.write_text(bad)
        o = verdict(rl, d)
        assert "missing or unusable RL baseline" in o and "WHOLE STEP" not in o, o
    path.write_text(json.dumps({"samples_s": 3.9}))
    o = verdict(rl, d)
    assert "SLOWDOWN 10x as coded" in o and "WHOLE STEP" in o, o
    empty = {**RL, "units": 0, "workload": {**RL["workload"], "step_s": []}}
    o = verdict({**rl, "prover": {"cheat": empty}}, d)
    assert "no whole call finished" in o, o
    print("test_verdict_cpu: PASS")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
