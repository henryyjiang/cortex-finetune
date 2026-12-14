"""evals/read_probe.py (probe_plan_20261129 Phase 0): the attention edits,
the lift / entropy / key statistics, the rebuilt carries, R and the reading
table -- CPU, no model -- plus the fact probe's --read_probe path end to end
on the stub v2 model, and the replica on a tiny real raven (cluster only:
it skips where the raven base cannot be built)."""
from __future__ import annotations

import json
import math
import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "evals"))
sys.path.insert(0, os.path.join(REPO, "tests"))

import read_probe as rp  # noqa: E402
from diag_babilong_dissect import Fact  # noqa: E402


def _P(H, S, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(H, S, S, generator=g)
    s = s + torch.full((S, S), float("-inf")).triu(1)
    return torch.softmax(s, -1)


# -- edits --------------------------------------------------------------------

def test_redistribute_moves_block_mass_onto_fact_rows_only():
    nE, L = 6, 5
    S = nE + L
    P = _P(2, S)
    real, blk, fact = (nE, S), (0, nE), [1, 4]
    Q = rp.redistribute(P, real, blk, fact)
    assert torch.allclose(Q.sum(-1), torch.ones(2, S), atol=1e-6)
    assert torch.allclose(Q[..., nE:, :nE].sum(-1), P[..., nE:, :nE].sum(-1), atol=1e-6)
    assert torch.equal(Q[..., nE:, nE:], P[..., nE:, nE:])          # tokens untouched
    assert torch.equal(Q[..., :nE, :], P[..., :nE, :])              # carried queries untouched
    other = [c for c in range(nE) if c not in fact]
    assert float(Q[..., nE:, other].abs().max()) == 0.0
    # in proportion to the model's own weights on the fact rows
    ratio_p = P[..., nE:, 1] / P[..., nE:, 4]
    ratio_q = Q[..., nE:, 1] / Q[..., nE:, 4]
    assert torch.allclose(ratio_p, ratio_q, rtol=1e-5)


def test_redistribute_onto_every_row_is_the_identity_and_refuses_foreign_columns():
    P = _P(3, 9)
    assert torch.allclose(rp.redistribute(P, (4, 9), (0, 4), [0, 1, 2, 3]), P, atol=1e-7)
    with pytest.raises(ValueError):
        rp.redistribute(P, (4, 9), (0, 4), [5])


def test_scale_carry_scores_touches_real_to_carry_logits_only():
    s = torch.randn(2, 8, 8)
    out = rp.scale_carry_scores(s, (3, 8), [(0, 2), (2, 3)], 2.0)
    assert torch.equal(out[..., 3:, :3], 2.0 * s[..., 3:, :3])
    out[..., 3:, :3] = s[..., 3:, :3]
    assert torch.equal(out, s)
    assert torch.equal(rp.scale_carry_scores(s, (3, 8), [(0, 3)], 1.0), s)


# -- statistics -------------------------------------------------------------

def test_lift_is_one_when_uniform_and_n_over_nf_when_all_on_the_facts():
    H, S, n = 4, 20, 8
    p = torch.zeros(H, S)
    p[:, :n] = 0.5 / n
    p[:, n:] = 0.5 / (S - n)
    r = rp.fact_lift(p, (0, n), [2, 5])
    assert r["lift_mw"] == pytest.approx(1.0)
    assert r["entropy"] == pytest.approx(1.0)
    assert r["carry_mass"] == pytest.approx(0.5)
    q = torch.zeros(H, S)
    q[:, [2, 5]] = 0.2
    q[:, n:] = 0.6 / (S - n)
    r = rp.fact_lift(q, (0, n), [2, 5])
    assert r["lift_mw"] == pytest.approx(n / 2)
    assert r["lift_head"] == [pytest.approx(n / 2)] * H
    assert r["entropy"] == pytest.approx(math.log(2) / math.log(n))


def test_planted_attention_scores_locates_and_uniform_does_not():
    """The plan's planted check: attention forced onto known rows must pass
    LOCATE_LIFT, uniform attention must not."""
    H, S, n, fact = 8, 40, 16, [3, 7, 11]
    planted = torch.full((H, S), 0.01)
    planted[:, fact] = 1.0
    planted = planted / planted.sum(-1, keepdim=True)
    uniform = torch.full((H, S), 1.0 / S)
    assert rp.fact_lift(planted, (0, n), fact)["lift_mw"] >= rp.LOCATE_LIFT
    assert rp.fact_lift(uniform, (0, n), fact)["lift_mw"] < rp.LOCATE_LIFT


def test_key_cos_separates_clustered_from_orthogonal_keys():
    d = 8
    k = torch.zeros(2, 6, d)
    k[:, 0] = k[:, 1] = torch.eye(d)[0]                   # two identical fact keys
    for j, c in enumerate(range(2, 6)):
        k[:, c] = torch.eye(d)[j + 1]                     # orthogonal others
    r = rp.key_cos(k, (0, 6), [0, 1])
    assert r["ff"] == pytest.approx(1.0)
    assert r["fo"] == pytest.approx(0.0)
    assert r["oo"] == pytest.approx(0.0)
    assert rp.key_cos(k, (0, 6), [0])["ff"] is None       # one fact row: undefined


# -- rebuilt carries ----------------------------------------------------------

def _f(person, room):
    return Fact("move", person, room, 0, 1, f"{person} went to the {room}.")


def test_chunk_classes_priority_and_straddle():
    facts = [_f("Mary", "kitchen"), _f("John", "garden"), _f("Mary", "office"),
             _f("Daniel", "hallway"), _f("John", "bedroom")]
    chunks = [(1, 1), (2, 2), (5, 5), (3, 4), (1, 1)]
    cls = rp.chunk_classes(facts, chunks, src=5, entity="Mary")
    assert cls == {5: "fact", 1: "conflict", 2: "distract", 3: "distract",
                   4: "distract"}


def test_neutral_pool_prefers_evicted_chunks():
    w = [torch.full((2, 3), float(c)) for c in range(6)]
    classes = {1: "fact", 3: "distract"}
    pool = rp.neutral_pool(w, row_chunks=[0, 0, 1, 1], classes=classes, n_prime=6)
    assert sorted(set(pool[:, 0].tolist())) == [2.0, 4.0, 5.0]   # 0 is still in the carry
    pool = rp.neutral_pool(w, row_chunks=[0, 2, 4, 5], classes=classes, n_prime=6)
    assert sorted(set(pool[:, 0].tolist())) == [0.0, 2.0, 4.0, 5.0]
    assert rp.neutral_pool(w, [1], {c: "distract" for c in range(6)}, 6) is None


def test_oracle_carry_replaces_only_unkept_rows_at_their_own_norm():
    H = 4
    g = torch.Generator().manual_seed(0)
    final = torch.randn(5, 2 * H, generator=g) * 3
    cls_e = ["fact", "distract", "conflict", "neutral", "fact"]
    cls_z = ["distract", "fact", "neutral", "neutral", "conflict"]
    pool = torch.randn(3, H, generator=g)
    ch = [(slice(0, H), cls_e, pool), (slice(H, None), cls_z, pool)]
    out = rp.oracle_carry(final, ch, {"fact"})
    for r, c in enumerate(cls_e):
        if c in ("fact", "neutral"):
            assert torch.equal(out[r, :H], final[r, :H])
        else:
            assert out[r, :H].norm() == pytest.approx(float(final[r, :H].norm()), rel=1e-5)
            assert not torch.allclose(out[r, :H], final[r, :H])
    dis = rp.oracle_carry(final, ch, {"fact", "distract"})
    assert torch.equal(dis[1, :H], final[1, :H]) and torch.equal(dis[0, H:], final[0, H:])
    assert not torch.equal(dis[2, :H], final[2, :H])
    assert rp.oracle_carry(final, [(slice(0, H), cls_e, None)], {"fact"}) is None
    assert torch.equal(rp.oracle_carry(final, [(slice(0, H), ["fact"] * 5, None)],
                                       {"fact"}), final)


# -- R and the reading --------------------------------------------------------

def test_read_recovery_ratio_of_means_and_refusal():
    donor, fiw = [5.0, 6.0, 7.0], [3.0, 4.0, 5.0]
    r = rp.read_recovery(donor, [5.0, 6.0, 7.0], fiw, n_boot=200)
    assert r["R"] == pytest.approx(0.0)
    r = rp.read_recovery(donor, [3.0, 4.0, 5.0], fiw, n_boot=200)
    assert r["R"] == pytest.approx(1.0) and r["ci"][0] == pytest.approx(1.0)
    r = rp.read_recovery(donor, [4.0, 5.0, 6.0], fiw, n_boot=200)
    assert r["R"] == pytest.approx(0.5)
    assert rp.read_recovery([3.0], [3.0], [4.0])["R"] is None    # fiw no better than donor
    # donor_x replaces the donor in the numerator only
    r = rp.read_recovery(donor, [4.0, 5.0, 6.0], fiw, n_boot=200, donor_x=[4.0, 5.0, 6.0])
    assert r["R"] == pytest.approx(0.0) and r["denominator"] == pytest.approx(2.0)


def _sc_item(own_s, donor_s, k=0.0, own_cands_other=9.0):
    return {"gold": "Kitchen", "distance": 1, "own_nll": 5.0 + k, "own": {"top1": False},
            "swap": {"donor_room": "garden",
                     "both": {"nll_gold": 6.0 + k, "picks_donor": False}},
            "read_probe": {"nll": {"fiw": 4.0 + k}, "sharpen_cands": {"1.5": {
                "own": {"kitchen": own_s + k, "garden": own_cands_other},
                "donor": {"kitchen": donor_s + k, "garden": 0.5}}}}}


def test_sharpen_control_cancels_a_generic_shift_and_keeps_a_specific_one():
    band = lambda d: "1"  # noqa: E731
    ks = [0.0, 0.1, -0.1, 0.2]
    # x1.5 lowers own AND donor gold NLL by 1 nat: R_ctl = R_own = 0.5
    s = rp.sharpen_control([_sc_item(4.0, 5.0, k) for k in ks], band, 100, 0)["1.5"]
    b = s["bands"]["all"]
    assert b["R_own"]["R"] == pytest.approx(0.5) and b["R_ctl"]["R"] == pytest.approx(0.5)
    assert s["generic_shift"] == pytest.approx(-1.0) and s["verdict"].startswith("GENERIC")
    assert s["top1_own"] == 0.0 and s["top1_sharp"] == 1.0
    assert s["picks_donor"] == 0.0 and s["picks_donor_sharp"] == 1.0
    assert set(s["bands"]) == {"all", "1"}
    # only own moves: the gain is the fact's, R_ctl = 1.0
    s = rp.sharpen_control([_sc_item(4.0, 6.0, k) for k in ks], band, 100, 0)["1.5"]
    assert s["bands"]["all"]["R_ctl"]["R"] == pytest.approx(1.0)
    assert s["verdict"].startswith("CONTENT")
    # an item without the donor pass (no swap donor) is left out; none at all -> {}
    half = _sc_item(4.0, 5.0)
    del half["read_probe"]["sharpen_cands"]["1.5"]["donor"]
    assert rp.sharpen_control([half], band, 100, 0) == {}
    assert rp.sharpen_control([{"read_probe": {"nll": {}}}], band, 100, 0) == {}


@pytest.mark.parametrize("R,paired,lift,want", [
    ({"own": 0.1, "oracle_attn": 0.15, "fact_neutral": 0.2}, {}, 3.0, "USE"),
    ({"own": 0.1, "oracle_attn": 0.6, "fact_neutral": 0.6},
     {"fact_conflict": {"R": 0.3, "R_neutral": 0.6}}, 1.1, "ORDER"),
    ({"own": 0.1, "oracle_attn": 0.6, "fact_neutral": 0.4}, {}, 1.1, "ADDRESSING"),
    ({"own": 0.1, "oracle_attn": 0.2, "fact_neutral": 0.6},
     {"fact_distract": {"R": 0.2, "R_neutral": 0.6}}, 3.0, "INTERFERENCE"),
    ({"own": 0.4, "oracle_attn": 0.5, "fact_neutral": 0.5}, {}, 3.0, "UNMATCHED"),
    ({"own": 0.1, "oracle_attn": None, "fact_neutral": 0.5}, {}, 3.0, "UNDECIDED"),
])
def test_phase0_reading_rows(R, paired, lift, want):
    assert rp.phase0_reading(R, paired, lift).startswith(want)


# -- the fact probe with --read_probe, end to end on the stub v2 model --------

def test_fact_probe_read_probe_end_to_end_on_the_stub(tmp_path, monkeypatch, capsys):
    import diag_fact_probe as F
    from test_babilong_dissect import FakeTok
    from test_fact_probe import _StubModel, _stories
    model, tok = _StubModel(), FakeTok()
    data = {"1k": _stories(30, 1), "2k": _stories(30, 2)}

    def fake_load(ckpt, name, slots, dtype, device, **k):
        print(f"[load] overlaid {ckpt}: 0 missing / 0 unexpected keys")
        return model.to(device), object()
    monkeypatch.setattr(F, "load_checkpoint", fake_load)
    monkeypatch.setattr(F, "load_bucket", lambda task, L, p, r: list(data[L]))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained",
                        lambda *a, **k: tok)
    out = tmp_path / "fp"
    assert F.main(["--model_name", "stub", "--checkpoint", "stub/chkpt.pt",
                   "--lengths", "1k", "2k", "--max_items", "15", "--folds", "3",
                   "--boot", "50", "--read_probe", "--out_dir", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    r = res["read_probe"]
    assert r["n_items"] > 0
    assert r["R"]["own"]["all"]["n"] == r["n_items"]
    assert r["R"]["fact_neutral"]["all"]["n"] > 0
    assert "oracle_attn" not in r["R"]                 # no transformer: no attention edits
    assert r["reading"].startswith("UNDECIDED")
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    probed = [it for it in items if it["read_probe"]
              and any((it["read_probe"].get("n_fact_rows") or {}).values())]
    assert probed
    for it in probed:
        rc = it["read_probe"]["row_classes"]["e"]
        assert sum(rc.values()) == _StubModel.KS
        assert rc["fact"] == it["read_probe"]["n_fact_rows"]["E"]
    # an item whose fact rows were all evicted gets no row conditions
    lap = _StubModel.KS // _StubModel.WV
    far = [it for it in items if it["distance"] > lap]
    assert far and all("no_fact_row" in it["read_probe"]["skips"] for it in far)
    assert "READING" in capsys.readouterr().out


# -- the replica on a tiny real raven (cluster) -------------------------------

def _tiny_v2():
    from test_cortex_eval import VOCAB, _build_raven
    torch.manual_seed(1234)
    m = _build_raven(use_memory=True, memory_slots=0, accum_vecs=4,
                     latent_carry=True, eos_token_id=VOCAB - 1,
                     prefix_memory="gated_v2", v2_pairing="independent",
                     gate_slots=16, gate_route="ring", gate_init="zero",
                     gate_fill="grow", prefix_eos_reset=False).eval()
    return m, VOCAB


def test_replica_edits_on_a_tiny_raven():
    m, vocab = _tiny_v2()
    T = 2
    steps = torch.tensor([T, 0])
    g = torch.Generator().manual_seed(0)
    st = None
    with torch.no_grad():
        for _ in range(5):
            x = torch.randint(0, vocab - 2, (1, 16), generator=g)
            st = m(input_ids=x, num_steps=steps, m_cross_in=st,
                   return_m_cross=True)["m_cross"]
    R = int(st.shape[1])
    q = torch.randint(0, vocab - 2, (1, 12), generator=g)
    pos = torch.arange(12).unsqueeze(0)

    def logits():
        torch.manual_seed(7)
        with torch.no_grad():
            return m(input_ids=q, num_steps=steps, position_ids=pos, m_cross_in=st,
                     return_m_cross=False, prefix_write=False,
                     prefix_read=True)["logits"].float()
    base = logits()
    probe = rp.ReadProbe(m, T)
    with probe:
        assert torch.equal(logits(), base)                 # replica is transparent
    probe.force_explicit = True
    with probe:
        expl = logits()
    assert torch.allclose(expl, base, atol=1e-4)
    probe.mode, probe.fact = "oracle", {"E": list(range(R))}
    with probe:
        assert torch.allclose(logits(), expl, atol=1e-5)  # onto every row = identity
    probe.fact = {"E": [0, 1]}
    with probe:
        assert not torch.allclose(logits(), expl, atol=1e-5)
    probe.mode, probe.alpha = "sharpen", 1.0
    with probe:
        assert torch.allclose(logits(), expl, atol=1e-5)
    probe.alpha = 3.0
    with probe:
        assert not torch.allclose(logits(), expl, atol=1e-5)
    probe.mode, probe.force_explicit, probe.capture_A, probe.rec = None, False, True, {}
    with probe:
        logits()
    assert probe.rec and all(0.0 <= v["E"]["carry_mass"] <= 1.0
                             and 0.0 <= v["E"]["entropy"] <= 1.0 + 1e-9
                             for v in probe.rec.values())
    probe.capture_A = False

    def fwd(ids, mc):
        with torch.no_grad():
            m(input_ids=ids, num_steps=steps, position_ids=pos, m_cross_in=mc,
              return_m_cross=False, prefix_write=False, prefix_read=True)
    lay = rp.check_layout(m, m.cortex, q, st, fwd, int(m.cortex.prefix.hidden_size),
                          dual=False)
    assert lay["nE"] == R and lay["min_cos_e"] > 0.999


# -- oracle retention (--restore) ---------------------------------------------

def _restore_case():
    """One E channel, 6 rows: r0 chunk 0, r1 an unwritten (zero) row that
    provenance pins on chunk 0, r2 chunk 1, r3/r4 the fact chunk 2 (write
    slots 1 and 3), r5 chunk 3."""
    H, W = 3, 4
    g = torch.Generator().manual_seed(0)
    final = torch.randn(6, H, generator=g) * 2
    final[1] = 0.0
    write = torch.randn(W, H, generator=g)
    final[3], final[4] = write[1], write[3]
    pool = torch.randn(2, H, generator=g)
    chunk, slot = [0, 0, 1, 2, 2, 3], [0, 0, 0, 1, 3, 0]
    return final, write, pool, [(slice(0, H), chunk, slot, write, pool)]


def test_restore_puts_missing_rows_into_the_oldest_written_rows():
    final, write, _, ch = _restore_case()
    out, info = rp.restore_carry(final, ch, src=2, keep_slots=[3, 0, 2, 1])
    assert torch.equal(out[3], final[3]) and torch.equal(out[4], final[4])  # kept stay put
    assert torch.equal(out[0], write[0]) and torch.equal(out[2], write[2])  # oldest go
    assert torch.equal(out[1], final[1]) and torch.equal(out[5], final[5])  # zero row never filled
    assert info == [{"restored": 2, "neutral_fill": 0, "evicted_chunks": [0, 1]}]


def test_restore_reuses_dropped_fact_slots_then_fills_neutral_at_their_norm():
    final, write, pool, ch = _restore_case()
    out, info = rp.restore_carry(final, ch, src=2, keep_slots=[3, 0])
    assert torch.equal(out[3], write[0]) and torch.equal(out[4], final[4])
    assert torch.equal(out[[0, 1, 2, 5]], final[[0, 1, 2, 5]])
    assert info[0] == {"restored": 1, "neutral_fill": 0, "evicted_chunks": []}
    out, info = rp.restore_carry(final, ch, src=2, keep_slots=[3])
    assert info[0]["neutral_fill"] == 1 and info[0]["restored"] == 0
    assert out[3].norm() == pytest.approx(float(final[3].norm()), rel=1e-5)
    assert torch.allclose(out[3] / out[3].norm(), pool[0] / pool[0].norm(), atol=1e-6)
    # every kept slot already there: the identity
    out, info = rp.restore_carry(final, ch, src=2, keep_slots=[1, 3])
    assert torch.equal(out, final) and info[0]["restored"] == info[0]["neutral_fill"] == 0


def test_restore_refuses_without_room_or_a_neutral_pool():
    final, write, _, ch = _restore_case()
    sl, chunk, slot, _, _ = ch[0]
    assert rp.restore_carry(final[3:5], [(sl, [2, 2], [1, 3], write, None)], 2,
                            [0, 1, 2, 3]) is None                    # no non-fact row
    assert rp.restore_carry(final, [(sl, chunk, slot, write, None)], 2, [3]) is None


def test_recovery_ratio_and_restore_reading():
    near = ([5.0] * 6, [3.5, 3.4, 3.6, 3.5, 3.5, 3.5], [3.0] * 6)       # R 0.75
    far = ([5.0] * 6, [4.0, 3.9, 4.1, 4.0, 4.0, 4.0], [3.0] * 6)        # R 0.50
    r = rp.recovery_ratio(far, near, n_boot=200)
    assert r["ratio"] == pytest.approx(0.5 / 0.75)
    assert r["ci"][0] <= r["ratio"] <= r["ci"][1]
    assert rp.recovery_ratio(far, ([5.0], [5.0], [6.0]))["ratio"] is None   # den <= 0
    assert rp.restore_reading(0.9, 0.7).startswith("RETENTION")
    assert "FEW ROWS" in rp.restore_reading(0.9, 0.7)
    assert rp.restore_reading(0.3, 0.2).startswith("AGE") and "QUORUM:" in rp.restore_reading(0.3, 0.2)
    assert rp.restore_reading(0.6, None).startswith("MIXED")
    assert rp.restore_reading(None, None).startswith("FAR n/a")


def test_restore_veto_passes_the_real_store_and_refuses_a_wrong_one():
    import diag_fact_probe as F
    H, W = 4, 3
    g = torch.Generator().manual_seed(1)
    writes = [(torch.randn(W, H, generator=g) * 3, torch.randn(W, H, generator=g))
              for _ in range(3)]
    cap = lambda s: torch.cat([s[..., :H] / s[..., :H].norm(dim=-1, keepdim=True) * 5,  # noqa: E731
                               s[..., H:]], -1)
    rows = [torch.cat([writes[c][0][j], writes[c][1][j]]) for c in (1, 2) for j in range(W)]
    final = cap(torch.stack(rows)[None])
    prov = {ch: F.provenance(final[0][:, sl], [w[i] for w in writes])
            for ch, sl, i in (("e", slice(0, H), 0), ("z", slice(H, None), 1))}
    assert prov["e"]["valid"] and prov["z"]["valid"]
    v = F.restore_veto(final, prov, writes, 2, H, True, cap)
    assert v["e"] < 1e-6 and v["z"] < 1e-6
    with pytest.raises(SystemExit):
        F.restore_veto(final, prov, writes, 2, H, True, lambda s: s)   # no cap: off


def test_fact_probe_restore_end_to_end_on_the_stub(tmp_path, monkeypatch, capsys):
    import diag_fact_probe as F
    from test_babilong_dissect import FakeTok
    from test_fact_probe import _StubModel, _stories
    model, tok = _StubModel(), FakeTok()
    data = {"1k": _stories(30, 1), "2k": _stories(30, 2)}

    def fake_load(ckpt, name, slots, dtype, device, **k):
        print(f"[load] overlaid {ckpt}: 0 missing / 0 unexpected keys")
        return model.to(device), object()
    monkeypatch.setattr(F, "load_checkpoint", fake_load)
    monkeypatch.setattr(F, "load_bucket", lambda task, L, p, r: list(data[L]))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained",
                        lambda *a, **k: tok)
    out = tmp_path / "fp"
    W = _StubModel.WV
    assert F.main(["--model_name", "stub", "--checkpoint", "stub/chkpt.pt",
                   "--lengths", "1k", "2k", "--max_items", "15", "--folds", "3",
                   "--boot", "50", "--restore", "2", str(W), "--out_dir", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    rs = res["restore"]
    assert rs["W"] == W and rs["ks"] == [2, W] and rs["n_items"] > 0
    assert rs["vetoes"]["e"] < 1e-6 and rs["vetoes"]["z"] < 1e-6
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    lap = _StubModel.KS // W
    near = [it for it in items if it["distance"] <= lap]
    far = [it for it in items if it["distance"] > lap]
    assert near and far
    for it in near:          # FIFO kept every fact row: K = W is the own carry
        full = it["restore"]["k"][str(W)]
        assert not full["changed"] and full["nll"] == it["own_nll"]
    for it in far:           # nothing survived: the whole set comes back
        assert it["restore"]["k"][str(W)]["restored"] == [W, W]
        assert it["restore"]["k"]["2"]["restored"] == [2, 2]
        assert it["restore"]["k"][str(W)]["changed"]
    assert any(it["restore"]["k"][str(W)]["nll"] != it["own_nll"] for it in far)
    assert "oracle retention" in capsys.readouterr().out


def test_readout_restore_branch_runs_before_the_gate_battery():
    r = open(os.path.join(REPO, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    i = r.index('if [ "${RESTORE:-}" = "1" ]')
    assert i < r.index('step "val NLL pg19"')
    blk = r[i:r.index("fi", r.index("exit $RC_ALL", i))]
    assert "--restore 2 4 8 16" in blk and '"$RES/restore"' in blk and "--read_probe" not in blk


# -- content-row retention (--retain, 2026-12-13) -----------------------------

def _retain_case():
    """5 chunks of a 4-row write, H = 3 E columns + 3 Z columns.  The natural
    carry holds chunks 3 and 4 whole, interleaved, with r4 unwritten."""
    H, W = 3, 4
    g = torch.Generator().manual_seed(0)
    writes = [torch.randn(W, H, generator=g) for _ in range(5)]
    pairs = [(3, 0), (4, 0), (3, 1), (4, 1), None, (3, 2), (4, 2), (3, 3), (4, 3)]
    final = torch.randn(len(pairs), 2 * H, generator=g)
    chunk, slot = [], []
    for r, p in enumerate(pairs):
        c, s = p or (0, 0)                    # provenance pins a zero row anywhere
        final[r, :H] = writes[c][s] if p else 0.0
        chunk.append(c)
        slot.append(s)
    return final, writes, chunk, slot, slice(0, H)


def test_retain_keeps_the_newest_chunk_and_older_keep_slots_first():
    final, writes, chunk, slot, sl = _retain_case()
    out, info = rp.retain_carry(final, sl, chunk, slot, writes, [1], whole=1)
    # target: chunk 4 whole + slot 1 of chunks 3, 2, 1, 0; chunk 3's slots 0/2/3 go
    assert torch.equal(out[0, :3], writes[2][1]) and torch.equal(out[5, :3], writes[1][1])
    assert torch.equal(out[7, :3], writes[0][1])
    for r in (1, 2, 3, 6, 8):                                 # kept rows stay put
        assert torch.equal(out[r], final[r])
    assert torch.equal(out[4], final[4]) and not out[4, :3].any()   # unwritten stays zero
    assert torch.equal(out[:, 3:], final[:, 3:])              # Z untouched
    assert info == {"changed": 3, "row_chunks": [2, 4, 3, 4, 1, 4, 0, 4]}


def test_retain_is_the_identity_when_the_carry_already_holds_the_target():
    final, writes, chunk, slot, sl = _retain_case()
    out, info = rp.retain_carry(final, sl, chunk, slot, writes, [0, 1, 2, 3])
    assert info["changed"] == 0 and torch.equal(out, final)   # keep all = FIFO
    with pytest.raises(ValueError):
        rp.retain_carry(final, sl, chunk, slot, writes, [4])
    with pytest.raises(ValueError):
        rp.retain_carry(final, sl, chunk, slot, writes, [])
    dup = list(slot)
    dup[0] = 1                                                 # two rows claim (3, 1)
    with pytest.raises(ValueError):
        rp.retain_carry(final, sl, chunk, dup, writes, [1])


def test_fact_probe_retain_end_to_end_on_the_stub(tmp_path, monkeypatch, capsys):
    import diag_fact_probe as F
    from test_babilong_dissect import FakeTok
    from test_fact_probe import _StubModel, _stories
    model, tok = _StubModel(), FakeTok()
    data = {"1k": _stories(30, 1), "2k": _stories(30, 2)}

    def fake_load(ckpt, name, slots, dtype, device, **k):
        print(f"[load] overlaid {ckpt}: 0 missing / 0 unexpected keys")
        return model.to(device), object()
    monkeypatch.setattr(F, "load_checkpoint", fake_load)
    monkeypatch.setattr(F, "load_bucket", lambda task, L, p, r: list(data[L]))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained",
                        lambda *a, **k: tok)
    W, KS = _StubModel.WV, _StubModel.KS
    base = ["--model_name", "stub", "--checkpoint", "stub/chkpt.pt", "--lengths", "1k",
            "2k", "--max_items", "15", "--folds", "3", "--boot", "50"]
    with pytest.raises(SystemExit):                            # no fiw without --restore
        F.main(base + ["--retain", "0,1", "--out_dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit):
        F.main(base + ["--restore", str(W), "--retain", f"0-{W}", "--out_dir", str(tmp_path / "y")])
    out = tmp_path / "fp"
    assert F.main(base + ["--restore", str(W), "--retain", "0,1", "2",
                          "--out_dir", str(out)]) == 0
    rs = json.loads((out / "results.json").read_text())["retain"]
    assert rs["sets"] == ["0,1", "2"] and rs["n_items"] > 0
    assert {"own", "full", "set 0,1", "retain 0,1", "set 2", "retain 2"} == set(rs["R"])
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    assert all(it["src_facts"] >= 1 for it in items)
    reach = {"0,1": (KS - W) // 2, "2": KS - W}                # older chunks a SET reaches
    rescued = 0
    for it in items:
        for n, k in (("0,1", 2), ("2", 1)):
            r = it["restore"]["retain"][n]
            if it["distance"] == 1:
                assert r["fact_rows"] == W                     # newest chunk kept whole
            elif it["distance"] <= 1 + reach[n]:
                assert r["fact_rows"] >= k                     # its SET rows survive
        assert "set:0,1" in it["restore"]["groups"]
        if it["survival"]["e"]["n_fact_rows"] == 0 and it["restore"]["retain"]["0,1"]["fact_rows"]:
            rescued += 1
            assert it["restore"]["retain"]["0,1"]["nll"] != it["own_nll"]
    assert rescued                                             # FIFO lost it, retention kept it
    assert "content-row retention" in capsys.readouterr().out


def test_readout_retain_branch_runs_before_the_gate_battery():
    r = open(os.path.join(REPO, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    i = r.index('if [ "${RETAIN:-}" = "1" ]')
    assert i < r.index('step "val NLL pg19"')
    blk = r[i:r.index("fi", r.index("exit $RC_ALL", i))]
    assert "--restore 16 --retain" in blk and '"$RES/retain"' in blk


# -- automatic keep rules (--retain RULE:K, 2026-12-14) -----------------------

def test_retain_takes_a_per_chunk_keep_and_an_empty_keep_for_an_unscored_chunk():
    final, writes, chunk, slot, sl = _retain_case()
    per = {0: [1], 1: [2], 2: [3], 3: [0]}
    out, info = rp.retain_carry(final, sl, chunk, slot, writes, per, whole=1)
    # chunk 4 whole, then chunk 3 slot 0 (kept), chunk 2 slot 3, chunk 1 slot 2, chunk 0 slot 1
    assert info["row_chunks"].count(4) == 4 and sorted(info["row_chunks"]) == [0, 1, 2, 3, 4, 4, 4, 4]
    held = {(c, s) for c, s in [(2, 3), (1, 2), (0, 1)]}
    got = {(c, s) for c in (0, 1, 2) for s in range(4) for r in range(9)
           if r != 4 and torch.equal(out[r, :3], writes[c][s])}
    assert got == held
    out2, _ = rp.retain_carry(final, sl, chunk, slot, writes, {0: [], 1: [], 2: [], 3: []})
    assert torch.equal(out2, final)                            # keeps nothing first: FIFO
    with pytest.raises(ValueError):
        rp.retain_carry(final, sl, chunk, slot, writes, {0: [9], 1: [], 2: [], 3: []})


def test_top_slots_breaks_ties_low_and_ranks_unscored_rows_last():
    s = [[0.1, 0.5, 0.5, 0.2], [None, 0.0, None, -1.0], None, [None] * 4]
    assert rp.top_slots(s, 2) == {0: [1, 2], 1: [1, 3], 2: [], 3: []}


def test_novelty_scores_a_moving_slot_above_a_constant_one():
    g = torch.Generator().manual_seed(0)
    base = torch.randn(3, 8, generator=g)
    writes = []
    for c in range(4):
        w = base.clone()
        w[1] = torch.randn(8, generator=g)                     # slot 1 holds the chunk
        writes.append(w)
    nov = rp.novelty_scores(writes)
    assert len(nov) == 4 and all(abs(r[0]) < 1e-6 and r[1] > 0.1 for r in nov)
    assert nov[0] == rp.novelty_scores([writes[0], writes[1]])[0]   # chunk 0 vs chunk 1
    assert rp.novelty_scores(writes[:1]) == [[0.0, 0.0, 0.0]]


def test_next_read_scores_attribute_forward_q_to_chunk_q_minus_1_only():
    # forward 1 read chunk 0's 2 rows; forward 2 read chunk 1's slot 1, chunk 0's
    # slot 0 and an unmatched row; chunk 2 is the newest (no next read)
    mass = [[], [0.3, 0.7], [0.5, 0.9, 0.2]]
    prov = [[(0, 0, True), (0, 1, True)], [(1, 1, True), (0, 0, True), (1, 0, False)]]
    s = rp.next_read_scores(mass, prov, 3, 2)
    assert s == [[0.3, 0.7], [None, 0.5], None]
    with pytest.raises(ValueError):
        rp.next_read_scores([[], [0.3]], prov, 3, 2)


def test_keep_attn_sums_real_token_mass_per_e_column():
    k = rp.KeepAttn.__new__(rp.KeepAttn)
    k.reset()
    k.col_mass.append(torch.zeros(2, dtype=torch.float64))
    P = _P(2, 7)
    lay = {"real": (4, 6), "E": (0, 2)}
    k.add_read(0, P, lay, None)
    k.add_read(1, P, lay, None)
    want = 2 * P[:, 4:6, 0:2].double().sum((0, 1))
    assert torch.allclose(torch.tensor(k.masses()[0], dtype=torch.float64), want)


def test_pair_similarity_finds_the_same_persons_earlier_move():
    g = torch.Generator().manual_seed(0)
    W, d, n = 6, 16, 6
    writes = [torch.randn(W, d, generator=g) for _ in range(n)]
    writes[1][3] = writes[4][3] + 0.1 * torch.randn(d, generator=g)   # chunk 1 = earlier move
    classes = {4: "fact", 1: "conflict", 2: "distract", 0: "distract"}
    ps = rp.pair_similarity(writes, classes, 4, {0: {"kitchen"}, 2: {"garden"}}, "Kitchen")
    by = {p["chunk"]: p for p in ps}
    assert sorted(by) == [0, 1, 2, 3] and by[3]["class"] == "neutral"   # older chunks only
    assert by[1]["class"] == "conflict" and by[1]["gap"] == 3
    assert by[0]["same_room"] and not by[2]["same_room"]
    assert by[1]["cos"][3] > 0.5 and all(abs(by[c]["cos"][3]) < by[1]["cos"][3] for c in (0, 2, 3))


def test_fact_probe_keep_rules_end_to_end_on_the_stub(tmp_path, monkeypatch, capsys):
    import diag_fact_probe as F
    from test_babilong_dissect import FakeTok
    from test_fact_probe import _StubModel, _stories
    model, tok = _StubModel(), FakeTok()
    data = {"1k": _stories(30, 1), "2k": _stories(30, 2)}

    def fake_load(ckpt, name, slots, dtype, device, **k):
        print(f"[load] overlaid {ckpt}: 0 missing / 0 unexpected keys")
        return model.to(device), object()
    monkeypatch.setattr(F, "load_checkpoint", fake_load)
    monkeypatch.setattr(F, "load_bucket", lambda task, L, p, r: list(data[L]))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained",
                        lambda *a, **k: tok)
    W = _StubModel.WV
    base = ["--model_name", "stub", "--checkpoint", "stub/chkpt.pt", "--lengths", "1k",
            "2k", "--max_items", "15", "--folds", "3", "--boot", "50", "--restore", str(W)]
    with pytest.raises(SystemExit):                            # read needs the replica
        F.main(base + ["--retain", "read:2", "--out_dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit):                            # K = W is plain FIFO
        F.main(base + ["--retain", f"novel:{W}", "--out_dir", str(tmp_path / "y")])
    with pytest.raises(SystemExit):
        F.parse_args(base + ["--retain", "best:2", "--out_dir", "z"])
    out = tmp_path / "fp"
    assert F.main(base + ["--retain", "0,1", "novel:2", "random:2", "--pair_sim",
                          "--out_dir", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    rs = res["retain"]
    assert rs["sets"] == ["0,1", "novel:2", "random:2"] and rs["keep_veto"] is None
    assert rs["slot_share"]["0,1"] == [0.5, 0.5, 0.0, 0.0]
    assert abs(sum(rs["slot_share"]["novel:2"]) - 1) < 1e-2
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    for it in items:
        r = it["restore"]["retain"]["novel:2"]
        if it["distance"] == 1:
            assert r["fact_slots"] is None and r["fact_rows"] == W
        else:
            assert len(r["fact_slots"]) == 2
            assert it["restore"]["groups"]["set:novel:2"]["slots"] == r["fact_slots"]
        assert sum(r["picked"]) == 2 * (it["n_prime_chunks"] - 1)
        assert all(p["chunk"] < it["src"] and len(p["cos"]) == W for p in it["pairs"])
    assert any(p["class"] == "conflict" for it in items for p in it["pairs"])
    assert {"conflict", "distract", "neutral"} <= set(res["pairs"]["n_pairs"])
    assert "same-person similarity" in capsys.readouterr().out


def test_readout_keeprules_branch_runs_before_the_gate_battery():
    r = open(os.path.join(REPO, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    i = r.index('if [ "${KEEPRULES:-}" = "1" ]')
    assert i < r.index('step "val NLL pg19"')
    blk = r[i:r.index("fi", r.index("exit $RC_ALL", i))]
    assert "--restore 16 --retain ${KEEP_RULES:-3,4,5 read:3 novel:3 random:3}" in blk
    assert "--pair_sim" in blk and '"$RES/keeprules"' in blk


def test_readout_transfer_branch_pairs_carry_with_no_carry_on_both_models():
    r = open(os.path.join(REPO, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    i = r.index('if [ "${TRANSFER:-}" = "1" ]')
    assert i < r.index('if [ -n "$IS_BABI" ] || [ "$LIMB" = "babi_ctrl" ]')   # [11] reaches it
    blk = r[i:r.index("\nfi\n", r.index("(TRANSFER) finished", i))]
    assert "v2capwarm|babi) ;;" in blk
    assert "--length_buckets 0 --max_examples 100 --num_chunks 0" in blk     # in view: one window
    assert 'qa1 qa2 qa3 qa4 qa5 qa6 qa7 qa8 qa9 qa10' in blk
    assert 'NC="--no_carry"' in blk and '--out_dir "$TR/$COND/$SRC"' in blk
    assert "--num_chunks 8 $BL $NC" in blk and "--rank_answers --pmi" in blk


def test_every_task_the_transfer_readout_runs_has_demos():
    sys.path.insert(0, os.path.join(REPO, "evals"))
    from eval_babilong import TASK_DEMOS, build_suffix
    for t in [f"qa{i}" for i in range(1, 11)]:
        assert len(TASK_DEMOS[t]) == 2 and build_suffix(t, "Q?").count("Example:") == 2
