"""v2_keep_policy (2026-12-19): the learned eviction, its two training signals
(backprop through contested swaps; measured row value), and the span packs that
let a question reach facts from earlier rows."""
from __future__ import annotations

import json
import os
import random
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in ("", "evals", "tools", "tests"):
    sys.path.insert(0, os.path.join(REPO, _p))

import check_babi_pack as C  # noqa: E402
import fit_keep_policy as fit  # noqa: E402
import measure_row_value as mrv  # noqa: E402
import prepare_recall_mix as M  # noqa: E402
from cortex_memory.buffers import PrefixGatedBufferV2  # noqa: E402
from cortex_memory.keep_policy import contested, retained_value_loss, row_novelty, split_top  # noqa: E402
from recipe_utils import RING_POINTER_ATTRS, WarmCarry, answer_extra, story_order  # noqa: E402
from test_babilong_dissect import FakeTok  # noqa: E402

D, W, K = 8, 4, 16


def _buf(**kw):
    torch.manual_seed(0)
    kw = {"carries_latent": True, "pairing": "independent", "keep_policy": True, **kw}
    return PrefixGatedBufferV2(D, n_vec=W, n_slots=K, **kw)


def _write(g, b=2):
    return torch.randn(b, W, D, generator=g), torch.randn(b, W, D, generator=g)


def test_a_valued_old_row_outlives_any_number_of_chunks():
    buf, g = _buf(), torch.Generator().manual_seed(1)
    # the score reads one content feature, never age or slot: rows 1 of chunk 0 carry it
    buf.e_scores = lambda s, n, nov: torch.cat([s, n], 1)[..., 0]
    state, writes = None, []
    for c in range(40):
        e, z = _write(g)
        e[..., 0] = e[..., 0].tanh()                                    # distinct, all < 1
        if c == 0:
            e[:, 1, 0] = 9.0
        writes.append(e)
        state = buf.merge(state, e, z)
    every = torch.cat(writes, 1)
    for b in range(2):
        want = every[b, :, 0].topk(K).indices.sort().values
        assert torch.equal(state[b, :, :D], every[b, want])            # global top-K, write order
        assert torch.equal(buf._e_age[b], 40 - want // W)              # 1 = the newest write
    assert int(buf._e_age.max()) == 40 and "_e_age" in RING_POINTER_ATTRS


def test_no_age_penalty_on_either_channel_and_off_is_the_old_buffer():
    g = torch.Generator().manual_seed(2)
    ws = [_write(g) for _ in range(9)]

    def run(age_prior, **kw):
        buf, s = _buf(**kw), None
        with torch.no_grad():
            buf.age_prior.fill_(age_prior)
            for h in buf.score_heads:
                torch.nn.init.normal_(h.weight, generator=torch.Generator().manual_seed(3))
        for e, z in ws:
            s = buf.merge(s, e, z)
        return s
    assert torch.equal(run(0.25), run(50.0))                           # beta is not read
    assert not torch.equal(run(0.25, keep_policy=False), run(50.0, keep_policy=False))
    assert not any(k.startswith("keep_net") for k in _buf(keep_policy=False).state_dict())


def test_contested_gradient_is_the_true_effect_of_each_swap():
    B, N, k = 1, 7, 5
    cand = torch.randn(B, N, D)
    s = torch.tensor([[3.0, -1.0, 2.0, 0.1, 1.0, 0.0, 4.0]], requires_grad=True)
    G = torch.randn(k, D)
    out, keep, drop = contested(cand, s, k)
    assert keep.tolist() == [[0, 2, 3, 4, 6]] and drop.tolist() == [[5, 1]]
    assert torch.equal(out.detach(), cand[:, keep[0]])                 # the forward is the hard choice
    (out[0] * G).sum().backward()
    for weak, dropped in ((3, 5), (4, 1)):                             # closest calls, paired
        swap = sorted(set(keep[0].tolist()) - {weak} | {dropped})
        effect = ((cand[0, keep[0]] - cand[0, swap]) * G).sum()
        p = torch.sigmoid(s[0, weak] - s[0, dropped]).item()
        assert s.grad[0, weak].item() == pytest.approx(p * (1 - p) * effect.item(), rel=1e-4)
        assert s.grad[0, dropped].item() == pytest.approx(-s.grad[0, weak].item(), rel=1e-4)
    assert s.grad[0, 0] == s.grad[0, 6] == 0


def test_backprop_reaches_the_policy_through_a_carry():
    buf, g, s = _buf(), torch.Generator().manual_seed(4), None
    for _ in range(7):
        s = buf.merge(s, *_write(g))
    s[..., :D].pow(3).sum().backward()
    assert buf.keep_net.head.weight.grad.abs().sum() > 0
    assert (buf.keep_net.start.grad != 0).all()                        # novelty's weight trains too


def test_frozen_writes_reach_the_policy_only_once_the_buffer_is_full():
    # keep_only crash 2026-12-21 (job 17456002): a cold window that never fills
    # the buffer has no contested swap, so its loss has no grad; train.py now
    # skips that backward instead of raising.
    buf, g, s = _buf(), torch.Generator().manual_seed(5), None
    for _ in range(K // W):                                            # fills, never contests
        s = buf.merge(s, *_write(g))
    assert not s.requires_grad
    s = buf.merge(s, *_write(g))                                       # first contested write
    assert s.requires_grad


def test_untrained_it_keeps_what_the_novelty_rule_found():
    # 30 chunks whose slots barely move, except a few rows that do: all must outlive the rest
    g = torch.Generator().manual_seed(6)
    rows = (torch.randn(2, 1, W, D, generator=g) + 0.05 * torch.randn(2, 30, W, D, generator=g)).view(2, -1, D)
    unique = [1, 2 * W + 3, 5 * W + 1, 12 * W, 25 * W + 2]              # one of them from chunk 0
    rows[:, unique] = 3 * torch.randn(2, len(unique), D, generator=g)
    buf, s = _buf(carries_latent=False), None
    for c in range(30):
        s = buf.merge(s, rows[:, c * W:(c + 1) * W])
    ids = mrv.locate_rows(s, rows)
    assert torch.equal(ids, fit.unroll(buf, rows)[0])                   # the offline fit sees the live buffer
    assert torch.allclose(buf._e_nov, row_novelty(rows, W).gather(1, ids), atol=1e-5)
    assert all(set(unique) <= set(i.tolist()) for i in ids)
    assert buf.last_novelty[0] > buf.last_novelty[1]
    assert {"_e_nov", "_e_prev"} <= set(RING_POINTER_ATTRS)
    buf._e_nov = None
    with pytest.raises(RuntimeError, match="another chain"):
        buf.merge(s, rows[:, :W])


@pytest.mark.parametrize("kw", [{"pairing": "paired"}, {"keep_novel": 2}])
def test_refusals(kw):
    with pytest.raises(ValueError, match="v2_keep_policy"):
        _buf(**kw)


# -- option 2: measured value -------------------------------------------------

def test_row_values_recover_additive_worth_and_sum_to_zero():
    R = 48
    true = torch.zeros(R, dtype=torch.float64)
    true[[5, 17, 30]] = torch.tensor([2.0, 1.0, -1.0], dtype=torch.float64)
    hands = mrv.deal(R, K, 400, torch.Generator().manual_seed(0))
    assert all(sorted(h.flatten().tolist()) == list(range(R)) for h in hands[:5])
    v = mrv.row_values(hands, 10.0 - true[hands].sum(-1), R)
    assert abs(float(v.sum())) < 1e-9
    assert v.argsort(descending=True)[:2].tolist() == [5, 17] and int(v.argmin()) == 30
    assert float(v[5]) == pytest.approx(2.0, abs=0.15)
    with pytest.raises(ValueError, match="deal"):
        mrv.deal(R + 1, K, 1, torch.Generator())


def test_marginal_values_equal_row_values_on_dealt_hands():
    R, g = 48, torch.Generator().manual_seed(1)
    hands = mrv.deal(R, K, 6, g)
    loss = torch.randn(*hands.shape[:2], dtype=torch.float64, generator=g)
    assert torch.allclose(mrv.marginal_values(hands, loss, R), mrv.row_values(hands, loss, R))


def test_around_hands_swap_every_other_row_in_once_and_see_redundancy():
    R, held = 48, torch.arange(8, 8 + K)                 # 16 held, 32 others
    hands = mrv.around_hands(held, R, K, 4, 3, torch.Generator().manual_seed(2))
    assert hands.shape == (3, 8, K)
    for rnd in hands:
        ins = rnd[~torch.isin(rnd, held)]
        assert sorted(ins.tolist()) == sorted(set(range(R)) - set(held.tolist()))   # each once
        outs = torch.cat([held[~torch.isin(held, h)] for h in rnd])
        assert torch.bincount(outs, minlength=R)[held].tolist() == [2] * K           # equally often
    # row 3 duplicates held row 10; row 40 is useful and held nowhere.  Around this
    # memory 3 is worth only what 10's swap-outs leave (1/4 of hands), 40 is worth 1
    many = mrv.around_hands(held, R, K, 4, 200, torch.Generator().manual_seed(3))
    has = lambda h, r: bool(torch.isin(h, torch.tensor(r)).any())  # noqa: E731
    loss = torch.tensor([[2.0 - has(h, [3, 10]) - has(h, [40]) for h in rnd] for rnd in many])
    v = mrv.marginal_values(many, loss, R, (held, torch.tensor(1.0)))
    assert float(v[40]) == pytest.approx(1.0, abs=0.05)
    assert float(v[3]) == pytest.approx(0.25, abs=0.08)
    assert float(v[10]) == pytest.approx(0.875, abs=0.08)
    with pytest.raises(ValueError, match="divide"):
        mrv.around_hands(held, R, K, 5, 1, torch.Generator())


def test_fit_replay_holds_what_the_buffer_held():
    # around-own values are worth to the buffer's memory; the fit replays the policy
    # offline from the recorded writes and must land on the same rows
    buf, g = _buf(carries_latent=False), torch.Generator().manual_seed(6)
    rows = torch.randn(2, 9 * W, D, generator=g)
    with torch.no_grad():
        assert torch.equal(fit.unroll(buf, rows)[0].sort(1).values, mrv.replay(buf, rows))


def test_replay_names_the_rows_a_buffer_holds():
    rows = torch.randn(2, 10 * W, D)
    fifo = PrefixGatedBufferV2(D, n_vec=W, n_slots=K)
    assert torch.equal(mrv.replay(fifo, rows), torch.arange(6 * W, 10 * W).expand(2, -1))
    with pytest.raises(RuntimeError, match="blends"):
        mrv.locate_rows(torch.randn(2, K, D), rows)


def test_fitting_measured_value_teaches_the_policy_to_hold_old_useful_rows():
    torch.manual_seed(0)
    n, chunks = 96, 16
    rows = torch.randn(n, chunks * W, D)
    useful = torch.rand(n, chunks * W) < 0.12                          # any chunk, any slot
    rows[..., 0] = torch.where(useful, 4.0, rows[..., 0].clamp(-1, 1))
    value = useful.float() + 0.5 * torch.randn(n, chunks * W)          # noisier than one row's worth
    buf = _buf()
    start = useful.gather(1, fit.unroll(buf, rows)[0]).float().sum() / useful.sum()
    learn = [p for k, p in buf.named_parameters() if k.startswith("keep_net.")]
    opt = torch.optim.AdamW(learn, lr=2e-3)
    for _ in range(120):                                               # novelty is noise here: unlearn it
        loss = fit.unroll(buf, rows, value)[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    ids = fit.unroll(buf, rows)[0]
    held = useful.gather(1, ids).float().sum() / useful.sum()
    oldest = useful[:, :2 * W] & torch.zeros_like(useful).scatter(1, ids, True)[:, :2 * W]
    assert float(held) > 0.9 > float(start)
    assert float(buf.keep_net.start[0]) < 1.0
    assert int(oldest.sum()) > 0.8 * int(useful[:, :2 * W].sum())      # not a recent summary


def test_value_loss_charges_a_seat_its_opportunity_cost():
    s = torch.zeros(1, 5, requires_grad=True)
    retained_value_loss(s, torch.tensor([[1.0, 0, 0, 0, 0]]), 3).backward()
    assert s.grad[0, 0] < 0 and (s.grad[0, 1:] >= 0).all()
    assert split_top(torch.tensor([[1.0, 5, 3, 2]]), 2)[0].tolist() == [[1, 2]]


# -- option 1: questions that reach back across rows ----------------------------

def test_story_order_walks_each_lane_through_one_story():
    g = lambda: torch.Generator().manual_seed(7)  # noqa: E731
    assert story_order(50, 1, 2, g()) == torch.randperm(50, generator=g()).tolist()
    order = torch.tensor(story_order(42, 4, 2, g())).view(-1, 4, 2)    # [stories / 2, row, lane]
    assert (order % 4 == torch.arange(4).view(1, 4, 1)).all()
    assert (order // 4 == order[:, :1] // 4).all()
    assert len(set(order.flatten().tolist())) == order.numel() == 40


def test_warm_carry_stays_inside_a_story():
    wc, buf = WarmCarry(0.75, max_chunks=8, n_chunks=8, span=4), _buf()
    warm = []
    for pos in range(2, 12):                                           # a resume lands mid-story
        warm.append(wc.start(buf, 1, pos=pos) is not None)
        wc.end(buf, torch.zeros(1, K, 2 * D))
    assert warm == [False, True, False, True, True, True, False, True, True, True]


def test_span_rows_cut_a_story_that_still_replays():
    tok = FakeTok()
    filler = (tok(" ".join(["word"] * 50), add_special_tokens=False).input_ids * 60)
    L, span = 8 * 128, 3
    rows = [filler[:L + 1] for _ in range(span)]
    backs = set()
    for seed in range(30):
        ids, meta = M.babi_row(M.join_rows(rows), random.Random(seed), tok, 8 * span, 8, 4, 8)
        cut = M.cut_rows(ids, span)
        assert [len(r) for r in cut] == [L + 1] * span
        assert all(a[-1] == b[0] for a, b in zip(cut, cut[1:]))        # the label of one row opens the next
        assert M.join_rows(cut) == ids
        m = C.row_meta(M.join_rows(cut), tok, 8 * span)
        assert m["ok"] and m["distance"] == meta["distance"]
        backs.add(meta["distance"] // 8)
    assert backs == {0, 1, 2}                                          # facts from earlier rows are asked about


def test_answer_weight_counts_an_answer_token_as_many():
    torch.manual_seed(0)
    logits, y = torch.randn(2, 10, 7), torch.randint(0, 7, (2, 10))
    y[1, :4] = -100
    ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    plain, n = ce.sum() / 16, 16
    got = plain + answer_extra(logits, y, [2, 0], 30.0)                # lane 0 ends in a 2-token answer
    assert got.item() == pytest.approx(((ce.sum() + 29 * ce[0, -2:].sum()) / n).item(), rel=1e-5)
    assert float(answer_extra(logits, y, [2, 1], 1.0)) == 0.0


def test_fact_reference_holds_the_needed_chunk_and_the_newest_rest():
    assert mrv.fact_rows(40, 4, 16, 8).tolist() == [8, 9, 10, 11] + list(range(28, 40))
    assert mrv.fact_rows(40, 4, 16, 2).tolist() == list(range(24, 40))    # already among the newest
    assert mrv.fact_rows(40, 4, 16, 0).tolist() == list(range(24, 40))    # the question chunk itself


def test_keep_only_freezes_all_but_the_keep_net():
    import cortex_graft
    m = torch.nn.Module()
    m.cortex, m.lm = torch.nn.Module(), torch.nn.Linear(2, 2)
    m.cortex.prefix = _buf()
    n = cortex_graft.set_keep_only_trainable(m)
    free = [k for k, p in m.named_parameters() if p.requires_grad]
    assert n == len(free) > 0 and all(k.startswith("cortex.prefix.keep_net.") for k in free)
    with pytest.raises(ValueError, match="frozen"):
        cortex_graft.set_keep_only_trainable(torch.nn.Linear(2, 2))


def _around_run(tmp_path, own_fn, swap=None):
    """A gated_v2 parent checkpoint + one around-own shard whose `own` comes from own_fn."""
    torch.manual_seed(7)
    run = tmp_path / "parent"
    (run / "checkpoint_1").mkdir(parents=True)
    parent = PrefixGatedBufferV2(D, n_vec=W, n_slots=K, carries_latent=False, pairing="independent")
    torch.save({"model": {fit.PRE + k: v for k, v in parent.state_dict().items()}},
               run / "checkpoint_1" / "chkpt.pt")
    (run / "cortex_diag.jsonl").write_text('{"step": 1}\n')
    n, chunks = 40, 9
    rows = torch.randn(n, chunks * W, D)
    vals = rows[..., 0].float().clamp(-2, 2).unsqueeze(1).repeat(1, 2, 1)   # learnable: worth = feature 0
    vals[:, :, ::7] = float("nan")                                    # rows never swapped: no worth
    (tmp_path / "rv").mkdir()
    torch.save({"rows": rows.half(), "ans": vals, "text": vals.clone(), "own": own_fn(rows),
                "dist": torch.randint(0, chunks, (n,)), "tasks": ["qa1"] * n,
                "geometry": {"W": W, "K": K, "D": D, "chunks": chunks},
                "checkpoint": str(run / "checkpoint_1"), "args": {"around_own": True, "swap": swap}},
               tmp_path / "rv" / "shard_000000.pt")
    return ["--values", str(tmp_path / "rv"), "--run", str(run), "--step", "1",
            "--out_run", str(tmp_path / "fit"), "--epochs", "4", "--batch", "8", "--text_weight", "0",
            "--lr", "1e-2"]


def test_fit_on_around_values_starts_where_they_were_measured(tmp_path):
    with torch.no_grad():
        argv = _around_run(tmp_path, lambda r: mrv.replay(_buf(carries_latent=False), r.half().float()))
    assert fit.main(argv) == 0
    rep = json.loads((tmp_path / "fit" / "keep_fit.json").read_text())
    assert rep["around_own"] is True and rep["text_weight"] == 0 and rep["epoch"] > 0
    assert rep["held_out"] == 3                                       # 6 held out: 3 choose, 3 report
    assert '"v2_keep_policy": 1' in (tmp_path / "fit" / "cortex_diag.jsonl").read_text()


def test_fit_refuses_around_values_from_another_memory(tmp_path):
    R = 9 * W
    argv = _around_run(tmp_path, lambda r: torch.arange(R - K, R).expand(len(r), -1))   # FIFO, not the policy
    with pytest.raises(SystemExit, match="not the one the values were measured around"):
        fit.main(argv)


def test_stay_near_keeps_the_fit_within_the_swapped_rows(tmp_path):
    # option 2c: around-own values hold within --swap rows of `own`, so the fit may not move further
    with torch.no_grad():
        argv = _around_run(tmp_path, lambda r: mrv.replay(_buf(carries_latent=False), r.half().float()), swap=2)
    assert fit.main(argv + ["--out_run", str(tmp_path / "free")]) == 0
    free = json.loads((tmp_path / "free" / "keep_fit.json").read_text())
    assert free["moved"] > 2 and free["moved_limit"] is None          # unlimited, it moves further
    assert fit.main(argv + ["--stay_near", "--price_lr", "1.0"]) == 0
    rep = json.loads((tmp_path / "fit" / "keep_fit.json").read_text())
    assert rep["moved_limit"] == 2 and rep["epoch"] > 0 and rep["moved"] < free["moved"]


def test_stay_near_needs_the_measured_swap(tmp_path):
    with torch.no_grad():
        argv = _around_run(tmp_path, lambda r: mrv.replay(_buf(carries_latent=False), r.half().float()))
    with pytest.raises(SystemExit, match="record their --swap"):
        fit.main(argv + ["--stay_near"])


def test_save_epochs_writes_every_epoch_from_the_start(tmp_path):
    # step 4: the forecast pick is not trusted, so every epoch goes on to the real-forward selection
    with torch.no_grad():
        argv = _around_run(tmp_path, lambda r: mrv.replay(_buf(carries_latent=False), r.half().float()))
    assert fit.main(argv + ["--save_epochs"]) == 0
    blob = torch.load(tmp_path / "fit" / "epochs.pt", weights_only=False)
    assert [e["epoch"] for e in blob["epochs"]] == list(range(5)) and blob["text_weight"] == 0
    assert all(k.startswith("keep_net.") for k in blob["epochs"][0]["state"])
    # epoch 0 is the start: loaded into a fresh buffer it replays what the buffer held
    rows = torch.randn(3, 9 * W, D)
    b = _buf(carries_latent=False)
    b.load_state_dict(blob["epochs"][0]["state"], strict=False)
    with torch.no_grad():
        assert torch.equal(fit.unroll(b, rows)[0].sort(1).values, mrv.replay(_buf(carries_latent=False), rows))


def test_selection_blends_toward_the_start_and_pairs_its_report():
    import select_keep_policy as sel
    s0, s1, s2 = ({"keep_net.w": torch.full((2,), float(v))} for v in (0, 4, 8))
    blob = {"epochs": [{"epoch": 0, "pred": 0.0, "state": s0}, {"epoch": 1, "pred": 0.5, "state": s1},
                       {"epoch": 2, "pred": 0.9, "state": s2}]}
    c = sel.candidates(blob, 1, [0.25, 0.5])
    assert list(c) == ["e0", "e1", "e2", "e2@0.25", "e2@0.5"]       # blends of the best forecast only
    assert torch.equal(c["e2@0.25"]["keep_net.w"], torch.full((2,), 2.0))
    with pytest.raises(SystemExit, match="no epoch 0"):
        sel.candidates({"epochs": blob["epochs"][1:]}, 1, [0.5])
    rows = [{"dist": d, "e0": {"ans": 1.0, "text": 10.0}, "e2": {"ans": 1.0 - g, "text": 10.0}}
            for d, g in ((1, 0.2), (6, 0.4), (6, 0.6), (12, 0.1))]
    s = sel.summarize(rows, ["e2"], "e0", 0.03)["e2"]
    assert s["objective"][0] == pytest.approx(-0.325) and s["objective"][3] == 4
    assert s["ans 5-8"][0] == pytest.approx(-0.5) and s["ans 5-8"][3] == 2
    assert s["text"][0] == 0.0


def test_select_main_runs_end_to_end_on_a_stub_model(tmp_path, monkeypatch):
    # the selection loop (chain, replay, dedupe, choose, report, write) on a toy model
    import types
    import datasets
    import model_utils
    import prepare_recall_mix
    import select_keep_policy as sel
    import transformers
    V, L, N = 50, 16, 6
    torch.manual_seed(3)

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = _buf(carries_latent=False)                     # a submodule: moves with .to()
            self.cortex = types.SimpleNamespace(prefix=self.prefix, _store_e=lambda c: c)
            self.emb, self.head = torch.nn.Embedding(V, D), torch.nn.Linear(D, V)

        def forward(self, input_ids, num_steps=None, m_cross_in=None, return_m_cross=False, **kw):
            h = self.emb(input_ids)
            if return_m_cross:
                new = h.view(h.shape[0], W, -1, D).mean(2)
                return types.SimpleNamespace(m_cross=self.cortex.prefix.merge(m_cross_in, new))
            return types.SimpleNamespace(logits=self.head(h + m_cross_in.float().mean(1, keepdim=True)))

    model = Stub()
    monkeypatch.setattr(model_utils, "load_checkpoint", lambda *a, **k: (model.to(a[4]), None))
    monkeypatch.setattr(model_utils, "_unwrap", lambda m: m)
    monkeypatch.setattr(datasets, "load_from_disk", lambda p: [{"input_ids": [0] * 4097}] * 61000)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(sel, "story_rows", lambda ds, i, n: (lambda r: [r.randrange(V) for _ in range(n)])(random.Random(i)))
    monkeypatch.setattr(prepare_recall_mix, "babi_row", lambda base, rng, *a, **k: (
        base, {"distance": rng.randrange(N), "task": "qa1", "answer_len": 2, "probe_len": 4}))
    s0 = {"keep_net." + k: v.clone() for k, v in model.cortex.prefix.keep_net.state_dict().items()}
    s1 = {k: v + (0.5 * torch.randn_like(v) if "head" in k else 0) for k, v in s0.items()}
    torch.save({"epochs": [{"epoch": 0, "pred": 0.0, "state": s0}, {"epoch": 1, "pred": 0.1, "state": s1}],
                "text_weight": 0.03}, tmp_path / "epochs.pt")
    (tmp_path / "parent" / "checkpoint_1").mkdir(parents=True)
    torch.save({"model": {}}, tmp_path / "parent" / "checkpoint_1" / "chkpt.pt")
    (tmp_path / "parent" / "cortex_diag.jsonl").write_text('{"step": 1}\n')
    argv = ["--model_name", "x", "--checkpoint", str(tmp_path / "parent" / "checkpoint_1"),
            "--epochs", str(tmp_path / "epochs.pt"), "--run", str(tmp_path / "parent"), "--step", "1",
            "--out_run", str(tmp_path / "sel"), "--data", "x", "--stories", "8", "--batch", "2",
            "--chunks", str(N), "--seq_len", str(L), "--blend_top", "1", "--blends", "0.5"]
    try:
        rc = sel.main(argv)
    except SystemExit as e:
        assert "nothing written" in str(e)
        rc = None
    rep = json.loads((tmp_path / "sel" / "keep_select.json").read_text())
    assert rep["candidates"] == 3 and rep["stories"] == {"choose": 4, "report": 4}
    assert set(rep["report_vs_start"]) >= {"novel3", "newest", rep["chosen"]}
    assert rep["choose_objective_vs_start"]["e0"] == 0
    assert (rc == 0) == (tmp_path / "sel" / "checkpoint_1" / "chkpt.pt").exists()
    if rc == 0:
        saved = torch.load(tmp_path / "sel" / "checkpoint_1" / "chkpt.pt", weights_only=False)
        assert saved["keep_select"]["chosen"] != "e0" and any(k.startswith(fit.PRE + "keep_net.") for k in saved["model"])


def test_rules_mode_scores_every_rule_and_writes_the_pick(tmp_path, monkeypatch):
    # --rules: no epochs; novel3, the start, the 3 fixed arms and the 15-setting grid
    import types
    import datasets
    import model_utils
    import prepare_recall_mix
    import select_keep_policy as sel
    import transformers
    V, L, N = 1000, 64, 14                # 14 chunks of 16 rows: the 64-row buffer evicts
    torch.manual_seed(3)

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = PrefixGatedBufferV2(D, n_vec=16, n_slots=64, keep_policy=True)   # the real geometry
            self.cortex = types.SimpleNamespace(prefix=self.prefix, _store_e=lambda c: c)
            self.emb, self.head = torch.nn.Embedding(V, D), torch.nn.Linear(D, V)

        def forward(self, input_ids, num_steps=None, m_cross_in=None, return_m_cross=False, **kw):
            h = self.emb(input_ids)
            if return_m_cross:
                new = h.view(h.shape[0], 16, -1, D).mean(2)
                return types.SimpleNamespace(m_cross=self.cortex.prefix.merge(m_cross_in, new))
            return types.SimpleNamespace(logits=self.head(h + m_cross_in.float().mean(1, keepdim=True)))

    model = Stub()
    monkeypatch.setattr(model_utils, "load_checkpoint", lambda *a, **k: (model.to(a[4]), None))
    monkeypatch.setattr(model_utils, "_unwrap", lambda m: m)
    monkeypatch.setattr(datasets, "load_from_disk", lambda p: [{"input_ids": [0] * 4097}] * 100)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(sel, "story_rows", lambda ds, i, n: (lambda r: [r.randrange(V) for _ in range(n)])(random.Random(i)))
    monkeypatch.setattr(prepare_recall_mix, "babi_row", lambda base, rng, *a, **k: (
        base, {"distance": rng.randrange(N), "task": "qa1", "answer_len": 2, "probe_len": 4}))
    argv = ["--rules", "--model_name", "x", "--checkpoint", "x", "--out_run", str(tmp_path / "rs"),
            "--data", "x", "--stories", "8", "--batch", "2", "--chunks", str(N), "--seq_len", str(L),
            "--start_row", "0"]
    rc = sel.main(argv)
    rep = json.loads((tmp_path / "rs" / "keep_rules.json").read_text())
    assert len(sel.GRID) == 15 and len(sel.RULES) == 18                  # rr0.75 = the fixed rr arm
    assert set(rep["report_vs_novel3"]) == {"novel3", "start", *sel.RULES}
    assert rep["report_vs_novel3"]["novel3"]["text_per_tok"][0] == 0
    assert rep["stories"] == {"choose": 4, "report": 4}
    assert rc == (1 if rep["skip"] else 0) and rep["arms"]["tuned"] == rep["pick"]
    with pytest.raises(SystemExit, match="already written"):
        sel.main(argv)


def test_tuned_pick_follows_the_preregistered_rule():
    import select_keep_policy as sel

    def story(d, gains):
        s = {"dist": d, "n_text": 100, "novel3": {"ans": 1.0, "text": 300.0}}
        for nm in sel.GRID:
            g, t = gains.get(nm, (0.0, 0.0))
            s[nm] = {"ans": 1.0 - g, "text": 300.0 + t}
        return s
    jit = [0.01 * ((i % 5) - 2) for i in range(40)]                     # spread, so CIs exist
    far_win = {"rr1": (0.30, 0.0), "rr0.5": (0.50, 0.0), "rr0.875_m6": (0.20, 0.0)}
    rows = [story(12, {k: (g + j, 0.0) for k, (g, _) in far_win.items()}) for j in jit]
    # rr0.5 wins far but loses near answers; rr1 costs text; so rr0.875_m6 is the pick
    rows += [story(3, {"rr0.5": (-0.2 + j, 0.0), "rr1": (j, 2.0 + 10 * j)}) for j in jit]
    pick, table = sel.pick_tuned(rows)
    assert not table["rr0.5"]["eligible"] and not table["rr1"]["eligible"]
    assert pick == "rr0.875_m6" and table[pick]["objective_ans9plus"][0] == pytest.approx(-0.2)
    assert sel.rule_sets("rr0.625_m8") == ["v2_keep_novel=3", "v2_keep_novel_mode=rr",
                                           "v2_keep_novel_alpha=0.625", "v2_keep_novel_min_new=8"]


# ---- policy gradient (2026-12-28, the last eviction test) ------------------

def test_plackett_luce_top_k_probabilities_sum_to_one():
    import itertools
    import pg_keep_policy as pg
    z = torch.tensor([[0.3, -1.0, 2.0, 0.5]])
    for K in (1, 2, 3):
        tot = sum(float(pg.pl_logp(z, torch.tensor([list(p) + [i for i in range(4) if i not in p]]), K).exp())
                  for p in itertools.permutations(range(4), K))
        assert tot == pytest.approx(1.0, abs=1e-5)


def test_sampled_unroll_keeps_k_rows_and_its_log_prob_has_grad():
    import pg_keep_policy as pg
    buf = _buf(carries_latent=False).float()
    rows = torch.randn(3, 6 * W, D, generator=torch.Generator().manual_seed(1))
    gen = torch.Generator().manual_seed(2)
    ids, logp = pg.sample_unroll(buf, rows, 0.5, gen)
    assert ids.shape == (3, K) and bool((ids.diff(1) > 0).all())          # write order, distinct
    assert logp.shape == (3,) and logp.requires_grad and bool((logp < 0).all())
    logp.sum().backward()
    assert buf.keep_net.start.grad is not None
    # a cold policy (tau -> 0) draws the greedy set
    cold = pg.sample_unroll(buf, rows, 1e-4, gen)[0]
    assert torch.equal(cold, fit.unroll(buf, rows)[0])


def test_advantage_is_leave_one_out_and_zero_on_ties():
    import pg_keep_policy as pg
    obj = torch.tensor([[1.0, 2.0, 3.0], [5.0, 5.0, 5.0]])
    adv = pg.advantages(obj)
    assert adv[0, 0] > 0 > adv[0, 2] and torch.allclose(adv[1], torch.zeros(3))
    assert torch.equal(pg.advantages(torch.ones(2, 3)), torch.zeros(2, 3))


def test_pg_main_writes_snapshots_the_selector_reads(tmp_path, monkeypatch):
    import types
    import datasets
    import model_utils
    import pg_keep_policy as pg
    import prepare_recall_mix
    import select_keep_policy as sel
    import transformers
    V, L, N = 50, 16, 6
    torch.manual_seed(3)

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.prefix = _buf(carries_latent=False)
            self.cortex = types.SimpleNamespace(prefix=self.prefix, _store_e=lambda c: c)
            self.emb, self.head = torch.nn.Embedding(V, D), torch.nn.Linear(D, V)

        def forward(self, input_ids, num_steps=None, m_cross_in=None, return_m_cross=False, **kw):
            h = self.emb(input_ids)
            if return_m_cross:
                new = h.view(h.shape[0], W, -1, D).mean(2)
                return types.SimpleNamespace(m_cross=self.cortex.prefix.merge(m_cross_in, new))
            return types.SimpleNamespace(logits=self.head(h + m_cross_in.float().mean(1, keepdim=True)))

    model = Stub()
    monkeypatch.setattr(model_utils, "load_checkpoint", lambda *a, **k: (model.to(a[4]), None))
    monkeypatch.setattr(model_utils, "_unwrap", lambda m: m)
    monkeypatch.setattr(datasets, "load_from_disk", lambda p: [{"input_ids": [0] * 4097}] * 61000)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None)
    monkeypatch.setattr(pg, "story_rows", lambda ds, i, n: (lambda r: [r.randrange(V) for _ in range(n)])(random.Random(i)))
    monkeypatch.setattr(prepare_recall_mix, "babi_row", lambda base, rng, *a, **k: (
        base, {"distance": rng.randrange(N), "task": "qa1", "answer_len": 2, "probe_len": 4}))
    argv = ["--model_name", "x", "--checkpoint", "ck", "--out_run", str(tmp_path / "pg"), "--data", "x",
            "--stories", "8", "--batch", "2", "--samples", "3", "--save_every", "2", "--lr", "1e-2",
            "--chunks", str(N), "--seq_len", str(L)]
    assert pg.main(argv) == 0
    blob = torch.load(tmp_path / "pg" / "epochs.pt", weights_only=False)
    eps = blob["epochs"]
    assert [e["epoch"] for e in eps] == [0, 1, 2] and eps[0]["pred"] == 0.0 and blob["text_weight"] == 0.03
    start = {"keep_net." + k: v for k, v in model.prefix.keep_net.state_dict().items()}
    assert all(torch.equal(eps[0]["state"][k], start[k].cpu()) for k in eps[0]["state"])   # snapshot 0 = start
    assert any(not torch.equal(eps[-1]["state"][k], eps[0]["state"][k]) for k in eps[0]["state"])
    assert torch.equal(model.prefix.keep_net.start.detach().cpu(), torch.tensor([1.0, 0.2]))   # chain untouched
    log = json.loads((tmp_path / "pg" / "pg_log.json").read_text())
    assert len(log["updates"]) == 4 and log["replay_faithful"] == 1.0
    assert set(sel.candidates(blob, 1, [0.5])) == {"e0", "e1", "e2", f"e{max(eps[1:], key=lambda e: e['pred'])['epoch']}@0.5"}
    with pytest.raises(SystemExit, match="already written"):
        pg.main(argv)
