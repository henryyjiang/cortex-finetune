"""probe_plan_20261129 Phase 1 conditional-limb flags in cortex_graft.prefix_pack:
carry_age_pos (L1+age: gated_v2 rows at age-bucket RoPE positions) and
carry_xbatch_frac (L1+contrast: training-only crossbatch row swap)."""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.dirname(__file__))

from test_cortex_graft import B, H, S, VOCAB, AttnRaven, _ids  # noqa: E402

NV, K = 4, 16
EOS = VOCAB - 1


def _v2(**kw):
    return AttnRaven(use_memory=True, memory_slots=0, prefix_memory="gated_v2",
                     accum_vecs=NV, accum_max=K, gate_slots=K, gate_route="ring",
                     gate_init="zero", gate_fill="grow", eos_token_id=EOS, **kw)


def _pack(model, carry, b=B):
    ids = _ids(b, S)
    emb = model.wte(ids)
    model.cortex.begin(carry, None, S, emb.device, emb.dtype)
    if not bool(model.cortex.prefix.summary_seeded):
        model.cortex.init_summary_from_embedding(model.wte.weight)
    pos = torch.arange(S).unsqueeze(0).expand(b, S)
    return model.cortex.prefix_pack(emb, pos, 1.0)


def test_age_positions_put_older_rows_further_from_the_tokens():
    m = _v2(carry_age_pos=True).eval()
    shift = K // NV
    for L in (1, 2, 4):
        carry = torch.randn(B, L * NV, H)
        packed, pos, n_pre, n_sum = _pack(m, carry)
        assert n_pre == L * NV
        want = [shift - (L - r // NV) for r in range(n_pre)]      # oldest first
        assert pos[0, :n_pre].tolist() == want
        assert pos[0, n_pre:n_pre + S].tolist() == list(range(1 + shift, S + 1 + shift))
        assert pos[0, -n_sum:].tolist() == list(range(S + 1 + shift, S + 1 + shift + n_sum))
        assert max(want) == shift - 1 and min(want) >= 0           # newest next to tokens
        assert torch.allclose(packed[:, :n_pre], carry)            # rows unchanged
    assert m.cortex._age_buckets == shift


def test_age_positions_off_is_the_old_layout():
    m = _v2().eval()
    _, pos, n_pre, _ = _pack(m, torch.randn(B, 2 * NV, H))
    assert pos[0, :n_pre].tolist() == [0] * n_pre
    assert pos[0, n_pre:n_pre + S].tolist() == list(range(1, S + 1))


def test_age_positions_refuse_a_buffer_without_age_order():
    with pytest.raises(ValueError, match="carry_age_pos"):
        AttnRaven(use_memory=True, memory_slots=0, prefix_memory="gated",
                  accum_vecs=NV, accum_max=K, gate_slots=K, gate_route="ring",
                  gate_init="zero", gate_fill="grow", eos_token_id=EOS,
                  carry_age_pos=True)


def test_crossbatch_swaps_whole_rows_from_another_batch_row_in_training_only():
    torch.manual_seed(0)
    m = _v2(carry_xbatch_frac=0.5)
    carry = torch.randn(2, 4 * NV, H)
    m.train()
    packed, _, n_pre, _ = _pack(m, carry, b=2)
    got = packed[:, :n_pre]
    own = (got - carry).abs().amax(-1) < 1e-6
    other = (got - carry.roll(1, dims=0)).abs().amax(-1) < 1e-6
    assert bool((own | other).all())                 # every row is own or the other doc's
    assert int((~own).sum()) == m.cortex._xbatch_rows > 0
    assert m.cortex._carried_state() is not None
    assert torch.equal(m.cortex._carried_state().to(carry.dtype), carry)   # merge keeps the real carry
    m.eval()
    packed, _, n_pre, _ = _pack(m, carry, b=2)
    assert torch.allclose(packed[:, :n_pre], carry) and m.cortex._xbatch_rows == 0


def test_crossbatch_refuses_a_single_row_micro_batch_and_bad_fractions():
    m = _v2(carry_xbatch_frac=0.25).train()
    with pytest.raises(ValueError, match="micro_batch_size >= 2"):
        _pack(m, torch.randn(1, 2 * NV, H), b=1)
    with pytest.raises(ValueError, match="carry_xbatch_frac"):
        _v2(carry_xbatch_frac=1.0)
