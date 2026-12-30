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


# ---- Q16 (2026-12-30): the novelty-rule round --------------------------------

def _items(d, ids_dists, R_of, rows_of=lambda dist: 3, seed=0):
    """FAR-probe items: donor 2.0, fact-in-window 0.0, own = 2 - 2 R (+ noise shared across arms)."""
    d.mkdir(parents=True)
    rng = random.Random(seed)
    with open(d / "items.jsonl", "w") as fh:
        for i, dist in ids_dists:
            noise = rng.gauss(0, 0.3)
            fh.write(json.dumps({"id": i, "distance": dist, "own_nll": 2.0 - 2.0 * R_of(dist) + noise,
                                 "swap": {"both": {"nll_gold": 2.0 + noise}},
                                 "restore": {"fiw": 0.0 + noise, "conflict_own": i.endswith(("0", "5"))},
                                 "survival": {"e": {"n_fact_rows": rows_of(dist)}}}) + "\n")


def _q16_dir(tmp, text=True):
    s8 = [(f"qa1/16k/{i}", 1 + i % 30) for i in range(400)]
    s32 = [(f"qa1/32k/{i}", 1 + i % 60) for i in range(200)]
    base = lambda dist: 0.5 if dist <= 8 else 0.2 if dist <= 17 else 0.0
    arms = {"novel": base, "keep_start": lambda d: base(d) + (0.1 if d >= 18 else 0),
            "rule_rr": lambda d: base(d) + (0.3 if d >= 18 else 0),                       # wins far, holds near
            "rule_ladder": lambda d: base(d) + (0.4 if d >= 18 else -0.1 if d <= 8 else 0),  # breaks near
            "rule_global": lambda d: base(d) - (0.05 if d >= 18 else 0)}                   # loses far
    for name, R in arms.items():
        _items(tmp / name, s8, R)
        _items(tmp / (name + "_32k"), s32, R, rows_of=lambda d: 0 if d >= 18 else 3)
    if text:
        (tmp / "rules_select").mkdir()
        (tmp / "rules_select" / "keep_rules.json").write_text(json.dumps({
            "arms": {"ladder": "ladder", "rr": "rr", "global": "global", "tuned": None},
            "report_vs_novel3": {a: {"text_per_tok": [0.001, -0.001, 0.003, 300]} for a in ("ladder", "rr", "global")}}))
    return str(tmp)


def test_q16_picks_the_arm_that_passes_every_bar(tmp_path):
    r = RT.q16(_q16_dir(tmp_path))
    a = r["arms"]
    assert a["rr"]["passes"]
    assert a["rr"]["pass_primary"] and a["rr"]["pass_near"] and a["rr"]["pass_text"]
    assert a["ladder"]["pass_primary"] and not a["ladder"]["pass_near"] and not a["ladder"]["passes"]
    assert not a["global"]["pass_primary"]
    assert a["tuned"] == {"missing": True}
    assert r["winner"] == "rr" and r["verdict"] == "WINNER rr"
    assert abs(a["rr"]["primary"][0] - 0.3) < 0.05 and a["rr"]["vs_start"]["primary"][0] > 0
    assert a["novel3"]["rows_by_band"]["34-"] < 3                       # the 32k set holds no far rows
    ids18 = sum(1 for i in range(400) if 1 + i % 30 >= 18) + sum(1 for i in range(200) if 1 + i % 60 >= 18)
    assert a["rr"]["primary"][3] == ids18                               # both sets pooled


def test_q16_without_the_text_job_nothing_passes(tmp_path):
    r = RT.q16(_q16_dir(tmp_path, text=False))
    assert not r["arms"]["rr"]["pass_text"] and r["verdict"] == "KEEP novel3"
    assert RT.q16(str(tmp_path / "nowhere"))["verdict"].startswith("MISSING")


def test_q16_cli_prints_the_table(tmp_path, capsys):
    assert RT.main(["--q16", _q16_dir(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Q16" in out and "WINNER rr" in out and "tuned   MISSING" in out
