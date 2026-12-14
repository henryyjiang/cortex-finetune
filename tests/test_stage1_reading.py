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


# -- Q6 (2026-12-13): content-row retention on the twin -----------------------

def _with_retain(items: dict, far: float, near: float = 0.5, d1: float = 0.5,
                 set_single: float = 0.45, set_busy: float = 0.45, seed: int = 0) -> dict:
    """SET "3,4,5": the retained carry recovers `far` at d 5-8, `d1` at d = 1,
    `near` elsewhere; the SET alone recovers set_single / set_busy of the gap
    on chunks with 1 / 2 facts (full restore recovers 0.5)."""
    rng = random.Random(seed)
    for k, it in enumerate(items.values()):
        n = rng.gauss(0, 0.05)
        d = it["distance"]
        rec = far if 5 <= d <= 8 else d1 if d == 1 else near
        it["src_facts"] = 1 + k % 2
        it["restore"]["retain"] = {"3,4,5": {"nll": 2 - rec + n, "conflict": k % 3 == 0,
                                             "conflict_natural": False}}
        s = set_single if it["src_facts"] == 1 else set_busy
        it["restore"]["groups"] = {"set:3,4,5": {"nll": 2 - s + n}}
    return items


def test_q6_pass_needs_the_far_gain_and_the_target():
    r = s1.q6(_with_retain(_items(0.1), far=0.4))["3,4,5"]
    assert r["guard"] and r["far_verdict"] == "HELPS" and r["verdict"] == "PASS"
    r = s1.q6(_with_retain(_items(0.1, seed=1), far=0.2, seed=1))["3,4,5"]
    assert r["verdict"] == "HELPS, UNDER TARGET"
    r = s1.q6(_with_retain(_items(0.1, seed=2), far=0.1, seed=2))["3,4,5"]
    assert r["verdict"] == "NO CHANGE" and r["stale_5_8"][3] > 0
    r = s1.q6(_with_retain(_items(0.1, seed=3), far=0.4, d1=0.1, seed=3))["3,4,5"]
    assert not r["guard"] and r["verdict"] == "BROKEN"


def test_q6_crowding_is_the_sets_share_on_busy_minus_single_fact_chunks():
    r = s1.q6(_with_retain(_items(0.1), far=0.4, set_busy=0.2))["3,4,5"]
    assert r["crowding_verdict"] == "CROWDED" and r["crowding"][0] < -0.3
    r = s1.q6(_with_retain(_items(0.1, seed=1), far=0.4, seed=1))["3,4,5"]
    assert r["crowding_verdict"] == "NOT CROWDED"
    small = dict(list(_with_retain(_items(0.1, seed=2), far=0.4, seed=2).items())[:40])
    assert s1.q6(small)["3,4,5"]["crowding_verdict"] == "n/a"   # < 30 per bucket


# -- Q7 (2026-12-14): automatic keep rules, stale-fact similarity -------------

def _with_rules(items: dict, far: dict, d1: float = 0.5, seed: int = 0) -> dict:
    """Retain conditions: name -> what it recovers at d 5-8 (0.5 elsewhere,
    `d1` at d = 1 for the rules).  Paired noise per item, as on one model."""
    rng = random.Random(seed)
    for it in items.values():
        n, d = rng.gauss(0, 0.05), it["distance"]
        it["restore"]["retain"], it["restore"]["groups"] = {}, {}
        for name, f in far.items():
            rec = f if 5 <= d <= 8 else d1 if d == 1 and ":" in name else 0.5
            it["restore"]["retain"][name] = {
                "nll": 2 - rec + n, "fact_slots": [3, 4, 5] if name.startswith("read") else [0, 1, 2]}
            it["restore"]["groups"][f"set:{name}"] = {"nll": 2 - 0.4 + n}
    return items


def _rules(read, novel=0.15, ref=0.308, **k):
    return {"3,4,5": ref, "read:3": read, "novel:3": novel, "random:3": 0.15, **k}


def test_q7a_a_rule_passes_when_it_beats_random_and_nears_the_reference():
    r = s1.q7a(_with_rules(_items(0.15), _rules(0.30)))
    assert r["repro"] and r["rules"]["read:3"]["verdict"] == "PASS"
    assert r["rules"]["read:3"]["fact_both_3_5"] == 1.0
    assert r["rules"]["novel:3"]["verdict"] == "NO BETTER THAN RANDOM"
    assert r["rules"]["random:3"]["verdict"] == "BASELINE"
    assert r["next"] == "limb keeps rows by read:3"
    r = s1.q7a(_with_rules(_items(0.15, seed=1), _rules(0.22), seed=1))
    assert r["rules"]["read:3"]["verdict"] == "BEATS RANDOM, UNDER REF"   # 0.22 < 0.8 x 0.308
    assert r["next"].endswith("LEARNED")


def test_q7a_guard_reproduction_and_the_read_vs_novel_tiebreak():
    r = s1.q7a(_with_rules(_items(0.15), _rules(0.30), d1=0.1))
    assert r["rules"]["read:3"]["verdict"] == "BROKEN"
    r = s1.q7a(_with_rules(_items(0.15, seed=1), _rules(0.40, ref=0.40), seed=1))
    assert not r["repro"] and "NOT COMPARABLE" in r["rules"]["read:3"]["verdict"]
    tie = s1.q7a(_with_rules(_items(0.15, seed=2), _rules(0.30, novel=0.30), seed=2))
    assert tie["next"] == "limb keeps rows by novel:3"   # read not ahead: the cheaper rule
    ahead = s1.q7a(_with_rules(_items(0.15, seed=3), _rules(0.40, novel=0.28), seed=3))
    assert ahead["next"] == "limb keeps rows by read:3"


def _with_pairs(items: dict, same: float, other: float, sd: float = 0.05,
                conflict_gap: int = 3, seed: int = 0) -> dict:
    """Per item: one conflict chunk, two distract, two no-fact chunks; slots
    3-5 carry `same` / `other` centred cosine.  A room-matched conflict chunk
    with cosine 1 must be ignored."""
    rng = random.Random(seed)

    def p(cls, gap, base, room=False):
        v = base + rng.gauss(0, sd)
        return {"class": cls, "gap": gap, "same_room": room, "cos": [0.0] * 3 + [v] * 3 + [0.0] * 10}
    for it in items.values():
        it["pairs"] = ([p("conflict", conflict_gap, same), p("distract", 1, other),
                        p("distract", 2, other), p("neutral", 4, other), p("neutral", 5, other),
                        p("conflict", 6, 1.0, room=True)])
    return items


def test_q7b_overwrite_viable_needs_a_clear_most_similar_stale_chunk():
    r = s1.q7b(_with_pairs(_items(0.1), 0.6, 0.1))
    assert r["verdict"] == "OVERWRITE VIABLE" and r["top1"] > 0.95
    assert abs(r["chance"] - 0.2) < 1e-9 and r["recency"] == 0.0 and not r["recency_flag"]
    weak = s1.q7b(_with_pairs(_items(0.1, seed=1), 0.2, 0.1, sd=0.2, seed=1))
    assert weak["effect"][1] > 0 and weak["verdict"] == "SAME PERSON CLOSER, TOO WEAK"
    none = s1.q7b(_with_pairs(_items(0.1, seed=2), 0.1, 0.1, seed=2))
    assert none["verdict"] == "NO PERSON SIGNAL"


def test_q7b_flags_recency_and_needs_enough_items():
    r = s1.q7b(_with_pairs(_items(0.1), 0.6, 0.1, conflict_gap=1))
    assert r["recency"] == 1.0 and r["recency_flag"]
    small = dict(list(_with_pairs(_items(0.1, seed=1), 0.6, 0.1, seed=1).items())[:20])
    assert s1.q7b(small)["verdict"].startswith("n/a")
