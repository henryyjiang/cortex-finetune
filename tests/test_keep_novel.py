"""v2_keep_novel (2026-12-15, stage 2): Q7a's novel:3 keep rule inside the
gated_v2 buffer.  The buffer must hold exactly the rows read_probe's
question-time rule picks, leave Z to gated_v2, and record each E row's chunk."""
from __future__ import annotations

import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "evals"))

from cortex_memory.buffers import PrefixGatedBufferV2, novel_survivors  # noqa: E402
from recipe_utils import RING_POINTER_ATTRS  # noqa: E402
import read_probe as rp  # noqa: E402

D, W, K, KEEP = 8, 16, 64, 3       # the real geometry: 64 rows, 16 per write, novel:3


def _buf(keep=KEEP, latent=True, pairing="independent"):
    torch.manual_seed(0)
    return PrefixGatedBufferV2(D, n_vec=W, n_slots=K, carries_latent=latent,
                               pairing=pairing, keep_novel=keep)


def _writes(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(2, W, D, generator=g), torch.randn(2, W, D, generator=g))
            for _ in range(n)]


def _where(e_rows, writes_e):
    """(chunk, slot) of each carry row, by exact match to a write."""
    bank = torch.cat(writes_e, 0)
    out = []
    for r in e_rows:
        hit = (bank == r).all(-1).nonzero()
        assert hit.numel() == 1, "a carry row is not exactly one write"
        out.append((int(hit) // W, int(hit) % W))
    return out


def test_the_buffer_holds_exactly_the_rows_q7s_novel_rule_keeps():
    buf, state, ws = _buf(), None, _writes(24)
    for n, (e, z) in enumerate(ws, start=1):
        state = buf.merge(state, e, z)
        assert state.shape[1] == min(n * W, K)
        for b in range(2):
            we = [w[0][b] for w in ws[:n]]
            where = _where(state[b, :, :D], we)
            keep = rp.top_slots(rp.novelty_scores(we), KEEP)
            _, info = rp.retain_carry(state[b, :, :D], slice(0, D),
                                      [c for c, _ in where], [s for _, s in where], we, keep)
            assert info["changed"] == 0, f"chunk {n}, lane {b}"
            # canonical order: chunks oldest first, the newest whole in slot order
            chunks = [c for c, _ in where]
            assert chunks == sorted(chunks)
            assert where[-W:] == [(n - 1, s) for s in range(W)]
            # age = chunks since the row's write, 1 for the newest
            assert buf.e_row_ages() == [n - c for c in chunks]
    assert max(buf.e_row_ages()) == buf.novel_age_buckets == 17   # 16 older chunks + the newest


def test_z_is_gated_v2s_own_choice():
    novel, plain = _buf(), PrefixGatedBufferV2(D, n_vec=W, n_slots=K, carries_latent=True,
                                               pairing="independent")
    plain.load_state_dict(novel.state_dict())
    for h in novel.score_heads:                       # a non-FIFO Z head
        torch.nn.init.normal_(h.weight, std=1.0)
    plain.load_state_dict(novel.state_dict())
    sn = sp = None
    for e, z in _writes(12):
        sn, sp = novel.merge(sn, e, z), plain.merge(sp, e, z)
        assert torch.equal(sn[..., D:], sp[..., D:])
    assert len(novel.last_replace_rate) == 1          # Z's decision only


def test_e_only_buffer_and_gradient_reaches_the_kept_writes():
    buf, state = _buf(latent=False), None
    ws = [w[0].requires_grad_() for w in _writes(9)]
    for e in ws:
        state = buf.merge(state, e)
    state.sum().backward()
    assert all(w.grad is not None for w in ws)
    assert int((ws[0].grad != 0).any(-1).sum()) > 0   # chunk 0 still holds kept rows


def test_survivors_rank():
    # 5 chunks at the real geometry: 80 rows -> 64; the oldest block keeps its 3
    # kept rows, the next loses its 3 highest non-kept rows
    blocks = tuple((c, W) for c in range(5))
    idx, left = novel_survivors(blocks, KEEP, K)
    assert left == ((0, 3), (1, 13), (2, 16), (3, 16), (4, 16))
    assert idx[:3] == [0, 1, 2] and idx[3:16] == list(range(16, 29))
    steady = tuple((c, 3) for c in range(16)) + ((16, W),)
    idx, left = novel_survivors(steady + ((17, W),), KEEP, K)
    assert [c for c, _ in left] == list(range(1, 18))   # the oldest chunk goes whole
    assert left[-2:] == ((16, 3), (17, W))


def test_a_carry_from_another_chain_is_refused():
    a, b = _buf(), _buf()
    sa = sb = None
    for e, z in _writes(6):
        sa = a.merge(sa, e, z)
    for e, z in _writes(2, seed=5):
        sb = b.merge(sb, e, z)
    e, z = _writes(1, seed=9)[0]
    with pytest.raises(RuntimeError, match="another chain"):
        b.merge(sa, e, z)


def test_the_record_travels_with_a_warm_carry():
    ws = _writes(14)
    ref, s_ref = _buf(), None
    for e, z in ws:
        s_ref = ref.merge(s_ref, e, z)
    buf, s = _buf(), None
    for e, z in ws[:7]:
        s = buf.merge(s, e, z)
    snap = {k: getattr(buf, k) for k in RING_POINTER_ATTRS if hasattr(buf, k)}
    buf.merge(None, *ws[0])                            # a side chain resets the record
    for k, v in snap.items():                          # what WarmCarry.start does
        setattr(buf, k, v)
    for e, z in ws[7:]:
        s = buf.merge(s, e, z)
    assert torch.equal(s, s_ref)


@pytest.mark.parametrize("kw,match", [({"keep": W}, "v2_keep_novel"),
                                      ({"pairing": "paired"}, "independent")])
def test_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        _buf(**kw)
