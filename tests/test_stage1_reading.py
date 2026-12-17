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


# ---- Q8: transfer to held-out bAbI tasks -----------------------------------

import json  # noqa: E402
import math  # noqa: E402


def _r(task, bucket, row, p, p_nc=None, n_prime=0):
    """A record whose gold 'a' holds probability p among 4 candidates."""
    nll = lambda q: [-math.log(q)] + [-math.log((1 - q) / 3)] * 3  # noqa: E731
    r = {"id": f"{task}/{bucket}/{row}", "task": task, "bucket": bucket, "gold": "a",
         "candidates": ["a", "b", "c", "d"], "cand_nll": nll(p), "n_prime_chunks": n_prime}
    if p_nc is not None:
        r["cand_nll_nocontext"] = nll(p_nc)
    return r


def _model(carry_p, story_p=0.6, n=60, seed=0, n_prime=0):
    """carry_p[task] = (p carry, p no carry) at 1k-8k (default chance both);
    story_p: p(gold) in view at 0k (no story: chance)."""
    rng = random.Random(seed)
    clamp = lambda p: min(0.95, max(0.05, p))  # noqa: E731
    out = {"inview": {}, "carry": {}, "nocarry": {}}
    for t in s1.TRAINED + s1.HELD:
        sp = story_p.get(t, 0.25) if isinstance(story_p, dict) else story_p
        for i in range(n):
            r = _r(t, "0k", i, clamp(sp + rng.gauss(0, 0.05)), p_nc=0.25, n_prime=n_prime)
            out["inview"][r["id"]] = r
        pc, pn = carry_p.get(t, (0.25, 0.25))
        for L in s1.LENGTHS:
            for i in range(n):
                e = rng.gauss(0, 0.05)
                a, b = _r(t, L, i, clamp(pc + e)), _r(t, L, i, clamp(pn + e))
                out["carry"][a["id"]], out["nocarry"][b["id"]] = a, b
    return out


def _carry(trained, held):
    return {**{t: trained for t in s1.TRAINED}, **{t: held for t in s1.HELD}}


def test_cand_L_is_chance_at_uniform_and_none_without_the_gold():
    assert abs(s1.cand_L(_r("qa4", "1k", 0, 0.25)) - math.log(4)) < 1e-9
    assert s1.cand_L(_r("qa4", "1k", 0, 0.9)) < 0.11
    assert s1.top1(_r("qa4", "1k", 0, 0.9)) == 1.0 and s1.top1(_r("qa4", "1k", 0, 0.1)) == 0.0
    bad = _r("qa4", "1k", 0, 0.5)
    bad["gold"] = "z"
    assert s1.cand_L(bad) is None and s1.top1(bad) is None


def test_held_out_gain_beyond_the_reference_is_learned_transfer():
    fb = _model(_carry((0.5, 0.3), (0.5, 0.3)))
    v2 = _model(_carry((0.3, 0.3), (0.3, 0.3)), seed=1)
    r = s1.q8(fb, v2)
    assert r["usable"] == list(s1.HELD)
    assert r["verdict"] == "TRANSFER (LEARNED)" and r["next"].startswith("problem 4")
    assert r["learned"][1] > 0 and r["trained"][1] > 0


def test_the_same_gain_before_babi_is_already_there():
    fb = _model(_carry((0.5, 0.3), (0.5, 0.3)))
    assert s1.q8(fb, _model(_carry((0.5, 0.3), (0.5, 0.3)), seed=1))["verdict"] == "TRANSFER (ALREADY THERE)"
    assert s1.q8(fb)["verdict"] == "TRANSFER (no v2 reference: learned n/a)"


def test_no_gain_hurts_and_a_dead_control():
    assert s1.q8(_model(_carry((0.5, 0.3), (0.3, 0.3))))["verdict"] == "NO TRANSFER"
    assert s1.q8(_model(_carry((0.5, 0.3), (0.2, 0.3))))["verdict"] == "CARRY HURTS"
    assert s1.q8(_model(_carry((0.3, 0.3), (0.5, 0.3))))["verdict"] == "INSTRUMENT FAILS"


def test_a_task_the_model_cannot_do_in_view_is_not_usable():
    story = {**{t: 0.6 for t in s1.TRAINED}, **{t: 0.25 for t in s1.HELD}}
    r = s1.q8(_model(_carry((0.5, 0.3), (0.5, 0.3)), story_p=story))
    assert r["usable"] == [] and r["verdict"] == "NO USABLE TASK"
    # stories that did not fit the window are not in view, however good
    r = s1.q8(_model(_carry((0.5, 0.3), (0.5, 0.3)), n_prime=1))
    assert r["usable"] == [] and r["tasks"]["qa4"]["n_fit"] == 0


def test_a_small_held_out_gain_is_weak():
    r = s1.q8(_model(_carry((0.7, 0.3), (0.35, 0.3))))
    assert r["verdict"].startswith("TRANSFER") and r["verdict"].endswith(", WEAK")


def test_q8_cli_reads_the_readout_layout(tmp_path, capsys, monkeypatch):
    for name, seed in (("fb", 0), ("v2", 1)):
        m = _model(_carry((0.5, 0.3), (0.5, 0.3)), seed=seed)
        for sub, recs in (("inview", m["inview"]), ("carry/b1k", m["carry"]), ("nocarry/b1k", m["nocarry"])):
            d = tmp_path / name / sub
            d.mkdir(parents=True)
            (d / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs.values()) + "\n")
    monkeypatch.setattr(sys, "argv", ["x", "--transfer", str(tmp_path / "fb"),
                                      "--transfer_ref", str(tmp_path / "v2")])
    assert s1.main() == 0
    out = capsys.readouterr().out
    assert "-> TRANSFER (ALREADY THERE)" in out and "qa10" in out


# -- Q9 / Q10 (2026-12-15): novelty keep in the buffer, chunk-age positions ----

def _novel(far_read: float, rows_9: float, seed: int = 0, d1: float = 0.5) -> dict:
    items = _items(far_read, seed=seed)
    for i, it in enumerate(items.values()):
        if it["distance"] == 1:
            it["own_nll"] += 0.5 - d1
        it["survival"] = {"e": {"n_fact_rows": rows_9 if it["distance"] >= 9 else 16}}
        it["restore"]["conflict_own"] = i % 2 == 0
    return items


def test_q9_works_in_chain_needs_the_rule_applied_and_the_far_gain():
    fb = _novel(0.15, 0.6)
    r = s1.q9(_novel(0.4, 2.3, seed=1), fb)
    assert r["verdict"] == "WORKS IN CHAIN" and r["ok"]
    assert set(r["split"]) == {"5-8 conflict", "5-8 clean", "9+ conflict", "9+ clean"}
    assert s1.q9(_novel(0.19, 2.3, seed=1), fb)["verdict"] == "HELPS, UNDER PROBE"
    assert s1.q9(_novel(0.4, 0.6, seed=1), fb)["verdict"] == "RULE NOT APPLIED"
    assert s1.q9(_novel(0.4, 2.3, seed=1, d1=0.2), fb)["verdict"] == "BROKEN"
    assert s1.q9(_novel(0.15, 2.3, seed=2), fb)["verdict"] == "NO CHANGE"


def test_q10_age_guard_and_instrument():
    novel = _novel(0.4, 2.3, seed=1)
    assert s1.q10(_novel(0.4, 2.3, seed=3), novel)["verdict"] == "USABLE"
    assert s1.q10(_novel(0.4, 2.3, seed=1), novel)["verdict"] == "AGE NOT APPLIED"
    assert s1.q10(_novel(0.4, 2.3, seed=3, d1=0.2), novel)["verdict"] == "AGE BREAKS THE READ"
    r9 = s1.q9(novel, _novel(0.15, 0.6))
    assert s1.q9_next(r9, s1.q10(_novel(0.4, 2.3, seed=3), novel)).startswith("train from fb")
    assert "twin + novel only" in s1.q9_next(
        r9, s1.q10(_novel(0.4, 2.3, seed=3, d1=0.2), novel))


# -- Q11 / Q12 (2026-12-17): step-5 trained limbs, the broader task mix --------

def _aged(novel_seed: int, stale: float, clean: float) -> dict:
    """novel-like items; at d >= 5 the age read recovers `stale` more on items whose
    carry holds a stale move and `clean` more on the others."""
    items = _novel(0.4, 2.3, seed=novel_seed)
    for it in items.values():
        if it["distance"] >= 5:
            it["own_nll"] -= stale if it["restore"]["conflict_own"] else clean
    return items


def test_q11_retention_target_guard_and_rule_instrument():
    twin, fb, zero = _novel(0.15, 0.6), _novel(0.15, 0.6, seed=5), _novel(0.3, 2.3, seed=6)
    r = s1.q11(twin, fb, _novel(0.4, 2.3, seed=1), zero_novel=zero)
    assert r["a"]["verdict"] == "HOLDS"
    assert r["b"]["verdict"] == "RETENTION WORKS" and r["b"]["vs_zero_verdict"] == "IMPROVES"
    assert s1.q11(twin, novel=_novel(0.25, 2.3, seed=1))["b"]["verdict"] == "HELPS, UNDER TARGET"
    assert s1.q11(twin, novel=_novel(0.4, 0.6, seed=1))["b"]["verdict"] == "RULE NOT APPLIED"
    assert s1.q11(twin, novel=_novel(0.4, 2.3, seed=1, d1=0.2))["b"]["verdict"] == "BROKEN"
    assert s1.q11(twin, novel=_novel(0.15, 2.3, seed=2))["b"]["verdict"] == "NO CHANGE"
    assert s1.q11(_novel(0.15, 0.6, d1=0.2), fb)["a"]["verdict"] == "READ LOST"


def test_q11_age_is_read_on_the_stale_items_and_flags_a_clean_cost():
    twin, novel = _novel(0.15, 0.6), _novel(0.4, 2.3, seed=1)
    r = s1.q11(twin, novel=novel, age=_aged(3, 0.2, 0.0))
    assert r["c"]["verdict"] == "AGE RESOLVES STALE"
    assert s1.q11_next(r) == "novelty keep goes into the gate limb, with chunk-age positions"
    assert s1.q11(twin, novel=novel, age=_aged(3, 0.2, -0.2))["c"]["verdict"] == \
        "AGE RESOLVES STALE, COSTS CLEAN"
    assert s1.q11(twin, novel=novel, age=_aged(3, 0.0, 0.0))["c"]["verdict"] == "NO AGE EFFECT"
    assert s1.q11(twin, novel=novel, age=_aged(1, 0.0, 0.0))["c"]["verdict"] == "AGE NOT APPLIED"
    r = s1.q11(twin, novel=_novel(0.15, 2.3, seed=2))
    assert s1.q11_next(r).startswith("the zero-update gain did not survive")


def _log(path, loss):
    path.write_text("".join(
        f"GPU: cuda:0 | Step: {2 * u} | Updates: {u} | Time/step: 1.0 | Tok/sec=  100.0 | "
        f"Loss: {loss(u):.4f} / log-ppl: 1.0 | Grad-Norm 1.0\n" for u in range(48559, 50559)))
    return str(path)


def test_q11_text_cost_pairs_updates_over_the_last_thousand(tmp_path):
    rng = random.Random(0)
    base = {u: 2.5 + rng.gauss(0, 0.2) for u in range(48559, 50559)}
    twin = _log(tmp_path / "t.out", lambda u: base[u])
    # the first 1,000 updates are ignored, however bad
    late = _log(tmp_path / "a.out", lambda u: base[u] + (0.5 if u < 49559 else 0.03))
    r = s1.text_cost(late, twin)
    assert r["verdict"] == "COST" and r["diff"][3] == 1000 and abs(r["diff"][0] - 0.03) < 1e-3
    early = _log(tmp_path / "b.out", lambda u: base[u] + (0.5 if u < 49559 else 0.0))
    assert s1.text_cost(early, twin)["verdict"] == "WITHIN BAR"


def _mix_models(mix_new, mix_held, twin_new=(0.2, 0.2), twin_held=(0.2, 0.2), mix_story=0.6):
    """p(gold) (carry, no carry) per task group; 0.2 leaves the gold off top-1, 0.5 puts it on."""
    def m(new, held, story, seed):
        cp = {**{t: (0.5, 0.2) for t in s1.TRAINED}, **{t: new for t in s1.MIX_TASKS},
              **{t: held for t in s1.MIX_HELD}}
        sp = {**{t: 0.6 for t in s1.TRAINED + s1.HELD}, **{t: story for t in s1.MIX_TASKS}}
        return _model(cp, story_p=sp, seed=seed)
    return m(mix_new, mix_held, mix_story, 0), m(twin_new, twin_held, 0.6, 1)


def test_q12_held_out_transfer_needs_the_mix_learned():
    mix, twin = _mix_models((0.5, 0.2), (0.5, 0.2))
    r = s1.q12(mix, twin)
    assert r["learned"] and r["verdict"] == "BROADER HELPS TRANSFER"
    assert r["held"][1] > 0 and r["held_spec"][1] > 0 and set(r["by_length"]) == set(s1.LENGTHS)
    assert s1.q12(*_mix_models((0.5, 0.2), (0.2, 0.2)))["verdict"] == "NO TRANSFER GAIN"
    assert s1.q12(*_mix_models((0.5, 0.2), (0.2, 0.5)))["verdict"] == "BROADER HURTS TRANSFER"
    r = s1.q12(*_mix_models((0.2, 0.2), (0.5, 0.2)))
    assert r["verdict"] == "MIX NOT LEARNED" and r["next"] == "a longer mix limb first"
    # learning the new tasks in view alone is enough for the instrument
    mix, twin = _mix_models((0.2, 0.2), (0.5, 0.2))
    for rec in twin["inview"].values():
        if rec["task"] in s1.MIX_TASKS:
            rec["cand_nll"] = rec["cand_nll"][1:] + rec["cand_nll"][:1]   # gold no longer top-1
    assert s1.q12(mix, twin)["verdict"] == "BROADER HELPS TRANSFER"


def test_spec_is_zero_when_every_candidate_moves_alike():
    a, b = _r("qa5", "1k", 0, 0.5), _r("qa5", "1k", 0, 0.5)
    b["cand_nll"] = [x + 0.7 for x in a["cand_nll"]]
    assert abs(s1.spec(a, b)) < 1e-12
    assert s1.spec(_r("qa5", "1k", 0, 0.6), _r("qa5", "1k", 0, 0.3)) > 0


def _write_items(d, items):
    d.mkdir(parents=True)
    (d / "items.jsonl").write_text("\n".join(json.dumps(v) for v in items.values()) + "\n")
    return str(d)


def test_q11_and_q12_cli(tmp_path, capsys, monkeypatch):
    rng = random.Random(0)
    base = {u: 2.5 + rng.gauss(0, 0.2) for u in range(48559, 50559)}
    args = ["x", "--fb", _write_items(tmp_path / "fb", _novel(0.15, 0.6, seed=5)),
            "--novel", _write_items(tmp_path / "zero", _novel(0.3, 2.3, seed=6)),
            "--far_twin", _write_items(tmp_path / "twin", _novel(0.15, 0.6)),
            "--far_novel", _write_items(tmp_path / "nv", _novel(0.4, 2.3, seed=1)),
            "--far_age", _write_items(tmp_path / "age", _aged(3, 0.2, 0.0)),
            "--log_twin", _log(tmp_path / "t.out", lambda u: base[u]),
            "--log_novel", _log(tmp_path / "n.out", lambda u: base[u] + 0.002),
            "--log_age", _log(tmp_path / "g.out", lambda u: base[u] + 0.03)]
    for name, m in zip(("mix", "mtwin"), _mix_models((0.5, 0.2), (0.5, 0.2))):
        for sub, recs in (("inview", m["inview"]), ("carry/b1k", m["carry"]), ("nocarry/b1k", m["nocarry"])):
            d = tmp_path / name / sub
            d.mkdir(parents=True)
            (d / "records.jsonl").write_text("\n".join(json.dumps(r) for r in recs.values()) + "\n")
    args += ["--mix", str(tmp_path / "mix"), "--mix_twin", str(tmp_path / "mtwin")]
    monkeypatch.setattr(sys, "argv", args)
    assert s1.main() == 0
    out = capsys.readouterr().out
    for s in ("-> RETENTION WORKS", "-> AGE RESOLVES STALE", "d text cost novel - twin",
              "-> WITHIN BAR", "-> COST", "NEXT -> novelty keep goes into the gate limb, with chunk-age",
              "-> BROADER HELPS TRANSFER", "qa8 answer outside the final window"):
        assert s in out, s
