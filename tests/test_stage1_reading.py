"""tools/stage1_reading.py: the pre-registered stage-1 verdicts on synthetic data."""
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import stage1_reading as s1  # noqa: E402


def _items(far_read: float, n: int = 300, seed: int = 0) -> dict:
    """qa1-like items: donor NLL 2, fact-in-window 1; the own read recovers
    `far_read` of the gap at d 5-8 and 0.5 elsewhere; full restore recovers 0.5."""
    rng, out = random.Random(seed), {}
    for i in range(n):
        dist = [1, 3, 6, 10][i % 4]
        rec = far_read if 5 <= dist <= 8 else 0.5
        noise = rng.gauss(0, 0.05)
        out[f"q{i}"] = {"id": f"q{i}", "distance": dist, "own_nll": 2 - rec + noise,
                        "swap": {"both": {"nll_gold": 2.0}},
                        "restore": {"fiw": 1.0, "k": {"4": {"nll": 1.7 + noise},
                                                      "16": {"nll": 1.5 + noise}}}}
    return out


def test_band_edges():
    assert [s1.band(d) for d in (1, 2, 4, 5, 8, 9)] == ["1", "2-4", "2-4", "5-8", "5-8", "9+"]


def test_better_far_read_helps_and_the_same_read_is_no_change():
    twin = _items(0.1)
    assert s1.q1(_items(0.4, seed=1), twin)["verdict"] == "HELPS"
    assert s1.q1(_items(0.1, seed=2), twin)["verdict"] == "NO CHANGE"


def test_a_lost_read_fails_the_guard_whatever_the_far_diff():
    lost = _items(0.4)
    for it in lost.values():
        it["restore"]["k"]["16"]["nll"] = 2.0          # full restore recovers nothing
    assert s1.q1(lost, _items(0.1))["verdict"] == "READ LOST"


def test_q2_erosion_and_flat_ceiling():
    r = s1.q2(_items(0.0, seed=3), _items(0.3, seed=4))
    assert r["erosion_verdict"] == "ERODES" and r["ceiling_verdict"] == "FLAT"


def test_q3_z_outlasts_e_when_its_influence_reaches_further():
    rng = random.Random(0)
    rows = list(range(100))
    E = {d: {r: (0.1 if d == 1 else 0.0) + rng.gauss(0, 0.002) for r in rows} for d in s1.NEAR}
    Z = {d: {r: 0.02 + rng.gauss(0, 0.002) for r in rows} for d in s1.NEAR}
    assert s1.q3(E, Z)["verdict"] == "Z OUTLASTS E"
    assert s1.q3(Z, E)["verdict"] == "E OUTLASTS Z"
    dead = {d: {r: -0.01 for r in rows} for d in s1.NEAR}
    assert s1.q3(E, dead)["verdict"].startswith("UNREAD")


# -- stage 2 (2026-12-11): Q4 = 4-row writes, Q5 = quarter-local writes --------

def _with_groups(items: dict, own: float, other: float, seed: int = 0) -> dict:
    """Add the anatomy groups: own / other quarter restores recover `own` / `other`."""
    rng = random.Random(seed)
    for it in items.values():
        n = rng.gauss(0, 0.05)
        it["restore"]["groups"] = {"own": {"nll": 2 - own + n}, "other": {"nll": 2 - other + n}}
    return items


def test_q4_reads_each_models_whole_chunk_for_the_guard():
    twin = _items(0.1)
    w4 = _items(0.4, seed=1)
    for it in w4.values():                         # a 4-row write: K = 16 does not exist
        it["restore"]["k"] = {"4": {"nll": 1.5}}
    r = s1.q4(w4, twin)
    assert r["guard"] and r["verdict"] == "HELPS"
    for it in w4.values():
        it["restore"]["k"]["4"]["nll"] = 1.95      # 4 rows lost the chunk
    assert s1.q4(w4, twin)["verdict"] == "READ LOST"


def test_q5_coverage_is_own_quarter_minus_opposite_quarter():
    twin = _with_groups(_items(0.1), 0.2, 0.2)
    local = _with_groups(_items(0.1, seed=1), 0.4, 0.1, seed=1)
    r = s1.q5(local, twin)
    assert r["coverage_verdict"] == "LOCAL" and r["verdict"] == "NO CHANGE"
    assert abs(r["coverage_twin"][0]) < 0.05 and 0.7 < r["own_share"] < 0.9
    flat = _with_groups(_items(0.1, seed=2), 0.2, 0.2, seed=2)
    assert s1.q5(flat, twin)["coverage_verdict"] == "NOT LOCAL"
