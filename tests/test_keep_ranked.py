"""v2_keep_novel_mode (2026-12-30): the ranked novelty rules (ladder, rr, global)
for the last training-free eviction round.  The shared ranking must reproduce
the shipping novel3 rule exactly when configured as it, and each rule must hand
out the seats its spec says."""
from __future__ import annotations

import os
import random
import sys
from collections import Counter

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from cortex_memory.buffers import (LADDER_SEATS, PrefixGatedBufferV2, novel_survivors,  # noqa: E402
                                   novelty_rank, ranked_keep, rule_keys)
from cortex_memory.keep_policy import novelty  # noqa: E402
from recipe_utils import RING_POINTER_ATTRS  # noqa: E402

D, W, K = 8, 16, 64


def _buf(mode, latent=False, **kw):
    torch.manual_seed(0)
    return PrefixGatedBufferV2(D, n_vec=W, n_slots=K, carries_latent=latent,
                               pairing="independent", keep_novel=kw.pop("k", 3),
                               keep_mode=mode, **kw)


def _writes(n, B=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(B, W, D, generator=g), torch.randn(B, W, D, generator=g)) for _ in range(n)]


def _run(buf, n, B=3, seed=1, latent=False):
    s = None
    for e, z in _writes(n, B, seed):
        s = buf.merge(s, e, z if latent else None)
    return s


def _per_age(buf, lane=0):
    return dict(sorted(Counter(buf._e_age[lane].tolist()).items()))


# ---- REGRESSION: the shared ranking configured as novel3 == novel_survivors ----

def _legacy_keep(blocks, k, Kseats):
    """novel_survivors' layout as rows: age from the block, rank = place in block."""
    last = blocks[-1][0]
    age = torch.tensor([[last - c + 1 for c, n in blocks for _ in range(n)]])
    rank = torch.tensor([[i for _, n in blocks for i in range(n)]])
    keys = rule_keys("novel", age, rank, torch.rand(age.shape), k=k)
    return ranked_keep(keys, Kseats)[0].tolist()


def _layouts():
    rng = random.Random(0)
    out = [(tuple((c, W) for c in range(n)), None) for n in range(1, 8)]
    for _ in range(400):                                  # random older blocks, newest whole
        nb = rng.randint(1, 30)
        out.append((tuple((c, rng.randint(1, W)) for c in range(nb - 1)) + ((nb - 1, W),), None))
    for k in (1, 2, 3, 4, 5):                             # the layouts the real buffer passes through
        blocks = ()
        for c in range(40):
            blocks += ((c, W),)
            out.append((blocks, k))
            if sum(n for _, n in blocks) > K:
                blocks = novel_survivors(blocks, k, K)[1]
    return out


def test_novel_config_reproduces_novel_survivors_exactly():
    n = 0
    for blocks, ks in _layouts():
        for k in ([ks] if ks else (1, 2, 3, 5)):
            for Kseats in (K, 48, 32):
                assert _legacy_keep(blocks, k, Kseats) == novel_survivors(blocks, k, Kseats)[0], (blocks, k)
                n += 1
    assert n > 3000


def test_novel3_steady_state_is_newest_16_plus_3_per_older_chunk():
    steady = tuple((c, 3) for c in range(16)) + ((16, W),)
    blocks = steady + ((17, W),)
    assert _legacy_keep(blocks, 3, K) == novel_survivors(blocks, 3, K)[0]
    assert len(novel_survivors(blocks, 3, K)[1]) == 17


# ---- the ranking itself, against a plain-python sort -------------------------

@pytest.mark.parametrize("mode,kw", [("ladder", {}), ("rr", {"alpha": 0.75}), ("rr", {"alpha": 0.5, "min_new": 8}),
                                     ("global", {"min_new": 6}), ("novel", {})])
def test_ranked_keep_matches_a_python_sort(mode, kw):
    rng = random.Random(3)
    for _ in range(50):
        ages = sorted((rng.randint(1, 40) for _ in range(80)), reverse=True)
        nov = [round(rng.random(), 2) for _ in ages]              # coarse: real ties
        age_t, nov_t = torch.tensor([ages]), torch.tensor([nov], dtype=torch.float64)
        rank = novelty_rank(age_t, nov_t)
        keys = rule_keys(mode, age_t, rank, nov_t, **kw)
        rows = list(range(len(ages)))
        ref = sorted(rows, key=lambda i: tuple(-float(kk[0, i]) for kk in keys) + (i,))[:K]
        assert ranked_keep(keys, K)[0].tolist() == sorted(ref)


def test_novelty_rank_is_descending_within_a_chunk_ties_to_the_earlier_row():
    age = torch.tensor([[2, 2, 2, 1, 1]])
    nov = torch.tensor([[0.1, 0.5, 0.5, 0.3, 0.9]])
    assert novelty_rank(age, nov).tolist() == [[2, 0, 1, 1, 0]]


# ---- allocation by rule (E-only, the real 64 x 16 geometry) -------------------

RR75 = {32: {1: 10, 2: 6, 3: 5, 4: 4, **dict.fromkeys((5, 6), 3), **dict.fromkeys(range(7, 14), 2),
             **dict.fromkeys(range(14, 33), 1)},
        64: {1: 8, 2: 5, 3: 4, **dict.fromkeys((4, 5), 3), **dict.fromkeys(range(6, 10), 2),
             **dict.fromkeys(range(10, 43), 1)}}


@pytest.mark.parametrize("n", [32, 64])
def test_round_robin_075_seats(n):
    buf = _buf("rr", keep_alpha=0.75)
    _run(buf, n)
    for b in range(3):
        assert _per_age(buf, b) == RR75[n]


def test_round_robin_05_starves_the_newest_unless_a_minimum_is_forced():
    plain, floor = _buf("rr", keep_alpha=0.5), _buf("rr", keep_alpha=0.5, keep_min_new=8)
    _run(plain, 64), _run(floor, 64)
    assert _per_age(plain)[1] < 8 <= _per_age(floor)[1]


@pytest.mark.parametrize("mode,kw", [("ladder", {}), ("rr", {}), ("global", {"keep_min_new": 6})])
def test_four_chunks_evict_nothing(mode, kw):
    buf = _buf(mode, **kw)
    ws = _writes(4)
    s = None
    for e, _ in ws:
        s = buf.merge(s, e)
    assert torch.equal(s, torch.cat([e for e, _ in ws], 1))


@pytest.mark.parametrize("n", [5, 9, 12, 20, 40, 64])
def test_ladder_floors_and_the_contest(n):
    buf = _buf("ladder")
    ws = _writes(n)
    s = None
    for e, _ in ws:
        s = buf.merge(s, e)
    rows, nov = torch.cat([e for e, _ in ws], 1), torch.cat(
        [novelty(ws[1][0], ws[0][0])] + [novelty(ws[c][0], ws[c - 1][0]) for c in range(1, n)], 1)
    for b in range(3):
        per = _per_age(buf, b)
        assert s.shape[1] == K
        for a, seats in enumerate(LADDER_SEATS, start=1):
            if a <= n:
                assert per.get(a, 0) >= seats, (n, a, per)
        _held_are_top_by_novelty(buf, s, rows, nov, b)


def _held_are_top_by_novelty(buf, s, rows, nov, b):
    """Every chunk holds its most novel rows (a held row's rank = its write rank)."""
    n = rows.shape[1] // W
    hit = (s[b].unsqueeze(1) == rows[b].unsqueeze(0)).all(-1).float().argmax(1)
    for c in range(n):
        held = sorted(int(i) % W for i in hit if int(i) // W == c)
        top = nov[b, c * W:(c + 1) * W].sort(descending=True, stable=True).indices[:len(held)]
        assert held == sorted(top.tolist()), (c, held)
    assert torch.allclose(buf._e_nov[b], nov[b, hit])


@pytest.mark.parametrize("n", [6, 17, 30, 64])
def test_global_cap_and_protected_newest(n):
    buf = _buf("global", keep_min_new=6)
    ws = _writes(n)
    s = None
    for e, _ in ws:
        s = buf.merge(s, e)
    rows = torch.cat([e for e, _ in ws], 1)
    nov = torch.cat([novelty(ws[1][0], ws[0][0])] + [novelty(ws[c][0], ws[c - 1][0]) for c in range(1, n)], 1)
    for b in range(3):
        per = _per_age(buf, b)
        assert s.shape[1] == K and per[1] >= 6
        if n >= 17:                                    # the cap binds: 16 + 3 * 16 >= 64
            assert all(m <= 3 for a, m in per.items() if a > 1), per
        _held_are_top_by_novelty(buf, s, rows, nov, b)


# ---- plumbing -----------------------------------------------------------------

def test_z_is_unchanged_by_the_e_rule():
    ranked, legacy = _buf("rr", latent=True), _buf("novel", latent=True)
    for h in ranked.score_heads:
        torch.nn.init.normal_(h.weight, std=1.0)
    legacy.load_state_dict(ranked.state_dict())
    sr = sl = None
    for e, z in _writes(12):
        sr, sl = ranked.merge(sr, e, z), legacy.merge(sl, e, z)
        assert torch.equal(sr[..., D:], sl[..., D:])


def test_the_record_travels_with_a_warm_carry():
    ws = _writes(20)
    ref, s_ref = _buf("ladder", latent=True), None
    for e, z in ws:
        s_ref = ref.merge(s_ref, e, z)
    buf, s = _buf("ladder", latent=True), None
    for e, z in ws[:9]:
        s = buf.merge(s, e, z)
    snap = {k: getattr(buf, k) for k in RING_POINTER_ATTRS if hasattr(buf, k)}
    buf.merge(None, *ws[0])
    for k, v in snap.items():
        setattr(buf, k, v)
    for e, z in ws[9:]:
        s = buf.merge(s, e, z)
    assert torch.equal(s, s_ref)


def test_ages_are_per_lane():
    buf = _buf("global", keep_min_new=6)
    _run(buf, 10)
    assert buf.novel_age_buckets == 0
    with pytest.raises(RuntimeError, match="per lane"):
        buf.e_row_ages()


@pytest.mark.parametrize("kw,match", [({"keep_mode": "bogus"}, "v2_keep_novel_mode"),
                                      ({"keep_mode": "rr", "k": 0}, "v2_keep_novel"),
                                      ({"keep_mode": "rr", "keep_alpha": 0}, "alpha"),
                                      ({"keep_mode": "rr", "keep_min_new": W + 1}, "min_new")])
def test_refusals(kw, match):
    mode = kw.pop("keep_mode")
    with pytest.raises(ValueError, match=match):
        _buf(mode, **kw)


def test_the_graft_passes_the_rule_through_and_refuses_age_positions():
    sys.path.insert(0, os.path.join(REPO, "tests"))
    from test_phase1_flags import _v2
    m = _v2(v2_keep_novel=3, v2_keep_novel_mode="rr", v2_keep_novel_alpha="0.625", v2_keep_novel_min_new=2)
    buf = m.cortex.prefix
    assert (buf.keep_mode, buf.keep_alpha, buf.keep_min_new, buf.keep_ranked) == ("rr", 0.625, 2, True)
    assert not _v2(v2_keep_novel=3).cortex.prefix.keep_ranked                 # default: the shipping rule
    with pytest.raises(ValueError, match="carry_age_pos"):
        _v2(v2_keep_novel=3, v2_keep_novel_mode="ladder", carry_age_pos=True)


def test_readout_rule_branch_runs_both_sets_into_their_own_dirs():
    r = open(os.path.join(REPO, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    i = r.index('if [ -n "${RULE:-}" ]; then')
    blk = r[i:r.index("exit $RC_ALL", i)]
    for rule in ("ladder) NSETS=\"$NSETS --set v2_keep_novel_mode=ladder\"",
                 "--set v2_keep_novel_mode=rr --set v2_keep_novel_alpha=0.75",
                 "--set v2_keep_novel_mode=global --set v2_keep_novel_min_new=6",
                 'NOUT="$RES/rule_$RULE"', "rules_select/keep_rules.json"):
        assert rule in blk, rule
    assert "--lengths 2k 4k 8k 16k --max_items 200" in blk and "--lengths 32k --max_items 200" in blk
    assert '--out_dir "${NOUT}_32k"' in blk and "is already written" in blk
    assert "--rules" in r and "--start_row 81000" in r
