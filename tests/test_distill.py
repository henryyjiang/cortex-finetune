"""L2 `distill` (probe_plan_20261129 second wave): recipe_utils.distill_kl and
distill_teacher_logprobs, plus the train.py / pm_limbs wiring that uses them."""
from __future__ import annotations

import os
import re
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from recipe_utils import distill_kl, distill_teacher_logprobs  # noqa: E402
from test_cortex_graft import B, S, VOCAB, _ids  # noqa: E402
from test_phase1_flags import EOS, _v2  # noqa: E402

STEPS = (0, 2)


def _read(rel):
    return open(os.path.join(ROOT, rel), encoding="utf-8").read()


# ─── the loss ───────────────────────────────────────────────────────────────

def test_kl_is_teacher_to_student_token_mean_over_scored_tokens():
    torch.manual_seed(0)
    s, t = torch.randn(2, 5, 7), torch.randn(2, 5, 7)
    labels = torch.tensor([[1, 2, -100, 3, 4], [-100, -100, 5, 6, 0]])
    tp = t.log_softmax(-1)
    m = labels != -100
    want = (tp.exp() * (tp - s.log_softmax(-1))).sum(-1)[m].mean()
    assert torch.allclose(distill_kl(s, tp, labels), want, atol=1e-6)
    # masked positions do not count
    s2 = s.clone()
    s2[~m] += 100 * torch.randn_like(s2[~m])
    assert torch.allclose(distill_kl(s2, tp, labels), want, atol=1e-6)


def test_kl_is_zero_at_the_teacher_and_grads_reach_only_the_student():
    torch.manual_seed(1)
    s = torch.randn(1, 4, 9, requires_grad=True)
    labels = torch.tensor([[1, 2, 3, 4]])
    assert float(distill_kl(s.detach(), s.detach().log_softmax(-1), labels)) == pytest.approx(0, abs=1e-6)
    kl = distill_kl(s, torch.randn(1, 4, 9).log_softmax(-1), labels)
    kl.backward()
    assert float(kl) > 0 and s.grad.abs().sum() > 0


# ─── the teacher pass ───────────────────────────────────────────────────────

def _chain(m, xs, teacher, steps=STEPS):
    """The training loop's order: teacher(g-1, g) BEFORE student(g)."""
    m_cross, m_prev, losses, carries, t_out = None, None, [], [], []
    for gi, xc in enumerate(xs):
        if teacher and gi:
            # fork: the model draws its initial latent state from the global RNG
            # on every forward (the real Raven does too), which is not a buffer
            # side effect and is all this isolates
            with torch.random.fork_rng():
                t_out.append(distill_teacher_logprobs(m, xs[gi - 1], xc, m_prev, steps, EOS))
        m_prev = None if m_cross is None else m_cross.detach()
        out = m(xc, num_steps=steps, labels=xc, m_cross_in=m_cross, return_m_cross=True)
        m_cross = out["m_cross"]
        losses.append(out["loss"].detach())
        carries.append(m_cross.detach())
    return losses, carries, t_out


def test_the_teacher_leaves_the_student_chain_bit_identical():
    torch.manual_seed(2)
    m = _v2().train()
    xs = [_ids() for _ in range(6)]           # 6 x NV rows: the buffer fills and merges
    torch.manual_seed(7)
    a_loss, a_carry, _ = _chain(m, xs, teacher=False)
    chunk_a = m.cortex.prefix._chunk
    torch.manual_seed(7)
    b_loss, b_carry, t_out = _chain(m, xs, teacher=True)
    assert m.cortex.prefix._chunk == chunk_a  # no merge on the side pass
    assert all(torch.equal(x, y) for x, y in zip(a_loss, b_loss))
    assert all(torch.equal(x, y) for x, y in zip(a_carry, b_carry))
    assert len(t_out) == 5 and t_out[0].shape == (B, S, VOCAB)
    assert torch.allclose(t_out[0].exp().sum(-1), torch.ones(B, S), atol=1e-5)


def test_on_the_real_model_the_teacher_leaves_the_chain_and_reads_z():
    """The babi limb's buffer on the real modeling file: gated_v2 independent,
    staggered Z spliced as columns.  The fake model has no Z columns, no
    labels=None head path and no output_details; this covers all three."""
    from test_j4_embeds import CL, W, K, _flags
    from test_j4_embeds import B as RB
    from test_j4_embeds import _build_raven
    torch.manual_seed(1234)
    m = _build_raven(**_flags(prefix_memory="gated_v2", v2_pairing="independent",
                              latent_encoding="staggered_state",
                              latent_embed_frozen=True)).train()
    steps = torch.tensor([0, 2])
    xs = [torch.randint(0, VOCAB - 1, (RB, CL)) for _ in range(K // W + 2)]
    torch.manual_seed(7)
    a_loss, a_carry, _ = _chain(m, xs, teacher=False, steps=steps)
    torch.manual_seed(7)
    b_loss, b_carry, t_out = _chain(m, xs, teacher=True, steps=steps)
    assert a_carry[-1].shape[1] == K                     # the ring filled and merged
    assert all(torch.equal(x, y) for x, y in zip(a_loss, b_loss))
    assert all(torch.equal(x, y) for x, y in zip(a_carry, b_carry))
    assert t_out[-1].shape[:2] == (RB, CL)               # vocab is padded on the real model
    assert torch.isfinite(t_out[-1]).all()
    assert torch.allclose(t_out[-1].exp().sum(-1), torch.ones(RB, CL), atol=1e-4)
    # Z reaches the teacher: zeroing the carry's Z half moves its prediction
    z_off = b_carry[-2].clone()
    z_off[..., z_off.shape[-1] // 2:] = 0
    torch.manual_seed(8)
    full = distill_teacher_logprobs(m, xs[-2], xs[-1], b_carry[-2], steps, EOS)
    torch.manual_seed(8)
    assert not torch.allclose(full, distill_teacher_logprobs(m, xs[-2], xs[-1], z_off, steps, EOS))


def test_the_teacher_reads_the_carry_and_the_verbatim_previous_chunk():
    torch.manual_seed(3)
    m = _v2().eval()
    x0, x1, x2 = _ids(), _ids(), _ids()
    carry = m(x0, STEPS, m_cross_in=None, return_m_cross=True)["m_cross"].detach()
    base = distill_teacher_logprobs(m, x1, x2, carry, STEPS, EOS)
    assert not torch.allclose(base, distill_teacher_logprobs(m, x1, x2, None, STEPS, EOS))
    assert not torch.allclose(base, distill_teacher_logprobs(m, _ids(), x2, carry, STEPS, EOS))


def test_the_teacher_sees_the_clean_carry_and_restores_training_mode():
    torch.manual_seed(4)
    m = _v2(carry_xbatch_frac=0.5).train()
    x0, x1, x2 = _ids(), _ids(), _ids()
    carry = m(x0, STEPS, m_cross_in=None, return_m_cross=True)["m_cross"].detach()
    torch.manual_seed(5)
    a = distill_teacher_logprobs(m, x1, x2, carry, STEPS, EOS)
    assert m.cortex.training and m.cortex._xbatch_rows == 0   # no swap ran
    m.eval()
    torch.manual_seed(5)
    assert torch.equal(a, distill_teacher_logprobs(m, x1, x2, carry, STEPS, EOS))


# ─── train.py and the launchers carry it ────────────────────────────────────

def test_train_py_default_off_and_persisted_on_both_sides():
    t, p = _read("train.py"), _read("tools/prepare_eval_checkpoint.py")
    assert "distill_lambda=0.0," in t
    assert '"distill_lambda",' in t and '"distill_lambda",' in p
    assert 'assert _dl == 0.0 or self.cortex["prefix_memory"]' in t


def test_the_loop_runs_the_teacher_first_and_logs_the_ce():
    t = _read("train.py")
    i = t.index("def cortex_fwd_bwd(")
    body = t[i:t.index("# NOT `use_memory AND cross_chunks > 1`", i)]
    teacher = body.index("t_logp = distill_teacher_logprobs(")
    prev = body.index("m_prev_in = None if m_cross is None else m_cross.detach()")
    student = body.index("out = model(xc, labels=yc")
    assert teacher < prev < student
    assert "x_chunks[gi - 1], xc, m_prev_in, num_steps, eos_id" in body
    assert "loss_g = loss_g + distill * kl" in body
    assert "kl_off += distill * chunk_w[gi] * kls[-1]" in body
    assert body.count("- kl_off") == 2           # both return paths log the CE
    assert 'cortex_diag_row["distill_kl"]' in t


def test_pm_limbs_trains_babi_distill_and_the_gate_reads_it_back():
    s = _read("pace/pm_limbs.sbatch")
    limbs = re.search(r"^LIMBS=\((.*)\)$", s, re.M).group(1).split()
    assert limbs.index("babi_distill") == 13 and limbs.index("babi_xb") == 12
    assert "case \"$LIMB\" in babi|babi_age|babi_xb|babi_distill) IS_BABI=1" in s
    assert 'babi_distill) READ="$READ --cortex.distill_lambda $DISTILL_LAMBDA" ;;' in s
    assert "DISTILL_LAMBDA=${DISTILL_LAMBDA:-1.0}" in s
    assert 'vals("distill_kl")' in s
    r = _read("pace/pm_limb_readout.sbatch")
    rl = re.search(r"^LIMBS=\((.*)\)$", r, re.M).group(1).split()
    assert rl.index("babi_distill") == 15 and rl.index("babi_xb") == 14
    assert "case \"$LIMB\" in babi|babi_age|babi_xb|babi_distill) IS_BABI=1" in r
