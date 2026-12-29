"""Q14's text-cost verdict (tools/read_last_tests.py, 2026-12-28) on made-up val NLL."""
import json
import os
import random
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
import read_last_tests as RT  # noqa: E402


def _arm(tmp, name, c1, rest):
    d = tmp / name
    d.mkdir()
    rng = random.Random(0)                                  # same noise per row in every arm: they pair
    rows = [{"row": i, "per_chunk": [3.0 + rng.gauss(0, 0.3) + c1] + [2.5 + rng.gauss(0, 0.3) + rest] * 7}
            for i in range(400)]
    (d / "val_nll_pg19.json").write_text(json.dumps({"per_sample": rows}))
    return str(d)


def test_text_cost_verdicts(tmp_path):
    s0 = _arm(tmp_path, "s0", 0, 0)
    r = RT.q14(_arm(tmp_path, "a100", 0.02, 0.02), _arm(tmp_path, "a25", 0.004, 0.003), s0)
    assert r["instrument"] and r["text"] == "WITHIN BAR" and r["verdict"] == "WITHIN BAR"
    assert abs(r["pg19"]["25 - 0 chunks2+"][0] - 0.003) < 1e-9 and r["pg19"]["25 - 0 chunks2+"][3] == 400 - 13
    assert RT.q14(_arm(tmp_path, "b100", 0.02, 0.02), _arm(tmp_path, "b25", 0.015, 0.0), s0)["text"] == "COST"
    assert RT.q14(_arm(tmp_path, "c100", 0.0, 0.0), _arm(tmp_path, "c25", 0.0, 0.0), s0)["text"] == "COST NOT REPRODUCED"
