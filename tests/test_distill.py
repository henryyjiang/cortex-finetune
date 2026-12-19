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

from recipe_utils import distill_kl, distill_prev_slice, distill_teacher_logprobs  # noqa: E402
from recipe_utils import TEACHER_DETAILS  # noqa: E402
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

def _chain(m, xs, teacher, steps=STEPS, params=None):
    """The training loop's order: teacher(g-1, g) BEFORE student(g)."""
    m_cross, m_prev, losses, carries, t_out = None, None, [], [], []
    for gi, xc in enumerate(xs):
        if teacher and gi:
            # fork: the model draws its initial latent state from the global RNG
            # on every forward (the real Raven does too), which is not a buffer
            # side effect and is all this isolates
            with torch.random.fork_rng():
                t_out.append(distill_teacher_logprobs(m, xs[gi - 1], xc, m_prev, steps, EOS, params=params))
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


# ─── the 2026-12-04 re-run: slice, 'cur' carry, frozen copy ─────────────────

def test_prev_slice_keeps_the_last_k_tokens():
    x = torch.arange(10).view(1, 10)
    assert distill_prev_slice(x, 0).shape == (1, 0)          # not x[:, -0:] = all
    assert torch.equal(distill_prev_slice(x, 3), x[:, 7:])
    assert torch.equal(distill_prev_slice(x, 10), x)
    assert torch.equal(distill_prev_slice(x, 512), x)        # >= length = all of it


def _real():
    from test_j4_embeds import CL, W, K, _flags
    from test_j4_embeds import B as RB
    from test_j4_embeds import _build_raven
    torch.manual_seed(1234)
    m = _build_raven(**_flags(prefix_memory="gated_v2", v2_pairing="independent",
                              latent_encoding="staggered_state",
                              latent_embed_frozen=True)).eval()
    return m, [torch.randint(0, VOCAB - 1, (RB, CL)) for _ in range(K // W + 2)]


def test_cur_teacher_with_no_text_is_the_student():
    """The probe's sanity cell (evals/diag_distill_teacher.py): carry = the
    student's own, no verbatim text, so the teacher IS the student's forward.
    std 0 = a zero initial latent state: the random one is drawn over the whole
    sequence, so the student's summary slots would change the tokens' draws."""
    m, xs = _real()
    m.config.init_values = dict(m.config.init_values, std=0.0)
    steps = torch.tensor([0, 2])
    m_cross = None
    for gi, xc in enumerate(xs):
        if gi:
            torch.manual_seed(50 + gi)
            t = distill_teacher_logprobs(m, distill_prev_slice(xs[gi - 1], 0), xc,
                                         m_cross, steps, EOS)
        torch.manual_seed(50 + gi)
        with torch.no_grad():
            out = m(xc, num_steps=steps, m_cross_in=m_cross, return_m_cross=True,
                    eos_mask=(xc == EOS), output_details=TEACHER_DETAILS)
        if gi:
            assert torch.allclose(t, out["logits"].float().log_softmax(-1), atol=1e-4)
        m_cross = out["m_cross"]


def test_the_frozen_teacher_keeps_the_start_weights_and_leaves_the_chain():
    """train.py's frozen teacher: the start weights as plain tensors, run through
    the student's own module.  Equal to the live model at equal weights, unmoved
    when the live weights move, the live model restored after, chain untouched."""
    m, xs = _real()
    steps = torch.tensor([0, 2])
    frozen = {n: p.detach().clone() for n, p in m.named_parameters()}
    with torch.no_grad():
        carry = m(xs[0], num_steps=steps, m_cross_in=None, return_m_cross=True)["m_cross"]

    def teach(params=None):
        torch.manual_seed(3)
        return distill_teacher_logprobs(m, distill_prev_slice(xs[1], 7), xs[2], carry, steps, EOS,
                                        params=params)
    start = teach()
    assert torch.equal(teach(frozen), start)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    moved = teach()
    assert not torch.allclose(moved, start, atol=1e-3)
    assert torch.equal(teach(frozen), start)     # frozen
    assert torch.equal(teach(), moved)           # the live weights came back
    torch.manual_seed(7)
    a_loss, a_carry, _ = _chain(m, xs, teacher=False, steps=steps)
    torch.manual_seed(7)
    b_loss, b_carry, _ = _chain(m, xs, teacher=True, steps=steps, params=frozen)
    assert all(torch.equal(x, y) for x, y in zip(a_loss, b_loss))
    assert all(torch.equal(x, y) for x, y in zip(a_carry, b_carry))


def test_train_py_validates_and_logs_the_rerun_knobs():
    t = _read("train.py")
    for k in ('distill_prev_tokens=512, distill_teacher_carry="prev"',
              "distill_frozen_teacher=False, distill_ramp_steps=0",
              'assert not (self.cortex["distill_frozen_teacher"] and self.resume_path)',
              "distill_teacher = {n: p.detach().clone() for n, p in",
              "t_prev, xc, t_in, num_steps, eos_id, params=distill_teacher)",
              'cortex_diag_row["distill_prev_len"]', 'cortex_diag_row["distill_teacher_frozen"]',
              'cortex_diag_row["distill_lambda_eff"]', 'cortex_diag_row["distill_teacher_cur"]'):
        assert k in t, k
    p = _read("tools/prepare_eval_checkpoint.py")
    for k in ("distill_prev_tokens", "distill_teacher_carry", "distill_frozen_teacher",
              "distill_ramp_steps"):
        assert f'"{k}"' in t and f'"{k}"' in p, k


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
    assert "distill_prev_slice(x_chunks[gi - 1], cfg.cortex[\"distill_prev_tokens\"])" in body
    assert "t_prev, xc, t_in, num_steps, eos_id, params=distill_teacher" in body
    # 'prev' = the carry that entered g-1 (the original), 'cur' = the student's
    assert 't_in = (m_prev_in if cfg.cortex["distill_teacher_carry"] == "prev"' in body
    assert body.index("d_ramp = int(") < body.index("chunk_w = chunk_loss_weights(")
    assert "loss_g = loss_g + distill * kl" in body
    assert "kl_off += distill * chunk_w[gi] * kls[-1]" in body
    assert body.count("- kl_off") == 2           # both return paths log the CE
    assert 'cortex_diag_row["distill_kl"]' in t


def test_pm_limbs_trains_babi_distill_and_the_gate_reads_it_back():
    s = _read("pace/pm_limbs.sbatch")
    limbs = re.search(r"^LIMBS=\((.*)\)$", s, re.M).group(1).split()
    assert limbs.index("babi_distill") == 13 and limbs.index("babi_xb") == 12
    assert "case \"$LIMB\" in babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1" in s
    assert ('babi_distill) READ="$READ --cortex.distill_lambda $DISTILL_LAMBDA '
            '--cortex.distill_prev_tokens $DISTILL_PREV --cortex.distill_teacher_carry $DISTILL_CARRY '
            '--cortex.distill_frozen_teacher $DISTILL_FROZEN --cortex.distill_ramp_steps $DISTILL_RAMP" ;;') in s
    assert "DISTILL_LAMBDA=${DISTILL_LAMBDA:-1.0}" in s
    # defaults = the original limb; a probe that did not pass refuses the run
    assert "DISTILL_PREV=512; DISTILL_CARRY=prev" in s
    assert "DISTILL_FROZEN=${DISTILL_FROZEN:-false}" in s and "DISTILL_RAMP=${DISTILL_RAMP:-0}" in s
    assert 'if not (d.get("pass") and d.get("sanity_ok")):' in s
    assert '"$DISTILL_LAMBDA" "$DISTILL_PREV" "$DISTILL_CARRY" "$DISTILL_FROZEN" "$ROWDROP_P" "${WRITE_LOCAL:-0}" "$WRITE_W" "$KEEP_NOVEL" "${AGE_POS:-0}" "$KEEP_POLICY" "$SPAN" <<\'GATE\'' in s
    assert 'vals("distill_kl")' in s and 'vals("distill_prev_len")' in s
    r = _read("pace/pm_limb_readout.sbatch")
    rl = re.search(r"^LIMBS=\((.*)\)$", r, re.M).group(1).split()
    assert rl.index("babi_distill") == 15 and rl.index("babi_xb") == 14
    assert "case \"$LIMB\" in babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1" in r
    assert 'python evals/diag_distill_teacher.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS' in r
    assert '--out_dir "$RES/teacher_probe"' in r and "exit $RC_ALL" in r


# ─── the teacher probe's pre-registered decision ────────────────────────────

def _probe():
    sys.path.insert(0, os.path.join(ROOT, "evals"))
    import diag_distill_teacher as d
    return d


def test_probe_decision_picks_the_best_nonzero_k_and_needs_margin_and_ci():
    d = _probe()
    base = {"gap": 0.0, "lo": -0.01, "hi": 0.01, "kl": 0.1}
    s = {f"{c}_{k}": dict(base) for c in d.CARRIES for k in d.KS}
    s["cur_0"] = dict(base, gap=0.9, lo=0.8)          # the sanity cell never wins
    s["cur_256"] = dict(base, gap=0.05, lo=0.04)
    s["prev_512"] = dict(base, gap=0.04, lo=0.03)
    dec = d.decide(s)
    assert dec["pass"] and (dec["distill_teacher_carry"], dec["distill_prev_tokens"]) == ("cur", 256)
    s["cur_256"] = dict(base, gap=0.05, lo=-0.001)    # CI touches 0
    dec = d.decide(s)
    assert not dec["pass"] and dec["distill_teacher_carry"] == "cur"
    s["cur_256"] = dict(base, gap=0.02, lo=0.015)     # under the margin, and now prev_512 is best
    dec = d.decide(s)
    assert dec["distill_prev_tokens"] == 512 and dec["pass"]
    s["prev_512"] = dict(base, gap=0.029, lo=0.02)
    assert not d.decide(s)["pass"]


def test_probe_ce_and_kl_count_only_scored_tokens():
    d = _probe()
    torch.manual_seed(9)
    t = torch.randn(1, 4, 6).log_softmax(-1)
    s = torch.randn(1, 4, 6).log_softmax(-1)
    y = torch.tensor([[1, -100, 3, 0]])
    ce_t, ce_s, kl, n = d.ce_kl(t, s, y)
    m = y[0] != -100
    assert n == 3
    assert ce_t == pytest.approx(float(-t[0][m].gather(-1, y[0][m][:, None]).sum()), abs=1e-5)
    assert ce_s == pytest.approx(float(-s[0][m].gather(-1, y[0][m][:, None]).sum()), abs=1e-5)
    assert kl == pytest.approx(float(distill_kl(s, t, y)) * n, abs=1e-5)
    assert d.ce_kl(s, s, y)[2] == pytest.approx(0, abs=1e-6)
