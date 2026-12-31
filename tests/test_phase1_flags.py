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


def test_keep_novel_age_positions_come_from_the_buffers_record():
    # v2_keep_novel (2026-12-15): E rows at (buckets - age), tokens up by
    # buckets - 1, so the newest write keeps its trained offset of 1
    m = _v2(carry_age_pos=True, v2_keep_novel=1).eval()
    buf = m.cortex.prefix
    A = buf.novel_age_buckets
    assert A == 1 + (K - NV)                           # k = 1: one row per older chunk
    state = None
    for n in range(1, 8):
        state = buf.merge(state, torch.randn(B, NV, H))
        packed, pos, n_pre, n_sum = _pack(m, state)
        ages = buf.e_row_ages()
        assert pos[0, :n_pre].tolist() == [A - a for a in ages]
        assert pos[0, n_pre - 1].item() == A - 1                    # newest: offset 1
        assert pos[0, n_pre:n_pre + S].tolist() == list(range(A, A + S))
        assert torch.allclose(packed[:, :n_pre], state)
    assert m.cortex._age_buckets == A
    with pytest.raises(ValueError, match="not the chain's"):
        _pack(m, state[:, :NV])                        # a carry the record does not describe


def test_keep_novel_without_gated_v2_is_refused():
    with pytest.raises(ValueError, match="v2_keep_novel"):
        AttnRaven(use_memory=True, memory_slots=0, prefix_memory="gated",
                  accum_vecs=NV, accum_max=K, gate_slots=K, gate_route="ring",
                  gate_init="zero", gate_fill="grow", eos_token_id=EOS,
                  v2_keep_novel=1)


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


# -- babi_rowdrop: carry_row_dropout (2026-12-06) ------------------------------

def test_row_dropout_omits_whole_rows_in_training_only_and_keeps_the_carry():
    torch.manual_seed(0)
    m = _v2(carry_row_dropout=0.5)
    carry = torch.randn(2, 4 * NV, H)
    m.train()
    packed, pos, n_pre, _ = _pack(m, carry, b=2)
    keep = m.cortex._row_keep
    assert 0 < keep.numel() < carry.shape[1]                 # some dropped, some kept
    assert n_pre == keep.numel() == carry.shape[1] - m.cortex._rowdrop_rows
    assert m.cortex._rows_carried == carry.shape[1]
    assert torch.allclose(packed[:, :n_pre], carry[:, keep])   # kept rows, in order, both docs
    assert pos[0, :n_pre].tolist() == [0] * n_pre
    assert pos[0, n_pre:n_pre + S].tolist() == list(range(1, S + 1))   # tokens unmoved
    assert torch.equal(m.cortex._carried_state().to(carry.dtype), carry)   # merge keeps all rows
    m.eval()
    _, _, n_pre, _ = _pack(m, carry, b=2)
    assert n_pre == carry.shape[1] and m.cortex._row_keep is None and m.cortex._rowdrop_rows == 0


def test_row_dropout_drops_the_same_rows_from_the_z_block():
    import torch.nn.functional as F
    from cortex_memory.health import latent_runtime
    from test_j4_embeds import D, _carry, _cortex
    from test_j4_embeds import _pack as j4_pack
    torch.manual_seed(3)
    g = _cortex(carry_row_dropout=0.5).train()
    st = _carry()
    packed, _, n_prefix, _, _ = j4_pack(g, st)
    keep, nE = g._row_keep, int(g._n_pre)
    assert nE == keep.numel() and n_prefix == 2 * nE and 0 < nE < st.shape[1]
    assert torch.allclose(packed[:, :nE], st[:, keep, :D])
    z_in = F.normalize(st[:, keep, D:], dim=-1)               # Z is rescaled, then the identity embed
    assert float((F.normalize(packed[:, nE:2 * nE], dim=-1) * z_in).sum(-1).min()) > 0.999
    rt = latent_runtime(g)
    assert rt["carry_row_dropout"] == 0.5
    assert rt["carry_rowdrop_rows"] == st.shape[1] - nE and rt["carry_rows_carried"] == st.shape[1]


def test_row_dropout_refuses_bad_rates_and_stacked_dropouts():
    with pytest.raises(ValueError, match="carry_row_dropout"):
        _v2(carry_row_dropout=1.0)
    with pytest.raises(ValueError, match="stacks two dropouts"):
        _v2(carry_row_dropout=0.5, carry_dropout=0.5)


def test_babi_rowdrop_is_wired_through_both_launchers():
    import re
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s = open(os.path.join(root, "pace/pm_limbs.sbatch"), encoding="utf-8").read()
    r = open(os.path.join(root, "pace/pm_limb_readout.sbatch"), encoding="utf-8").read()
    limbs = re.search(r"^LIMBS=\((.*)\)$", s, re.M).group(1).split()
    assert limbs.index("babi_rowdrop") == 14
    assert re.search(r"^LIMBS=\((.*)\)$", r, re.M).group(1).split().index("babi_rowdrop") == 16
    assert 'babi_rowdrop) READ="$READ --cortex.carry_row_dropout $ROWDROP_P" ;;' in s
    assert "babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1" in s
    assert "babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1" in r
    # the gate reads ROWDROP_P as sys.argv[14]
    args = re.search(r"^python - (.*) <<'GATE'$", s, re.M).group(1).split()
    assert args.index('"$ROWDROP_P"') + 1 == 14 and "float(sys.argv[14])" in s


def _run_limb_gate(tmp_path, limb, rows, p="0.5", local="0", width="16", keep="0", age="0",
                   policy="0", span="1", mode="", channel=""):
    """pm_limbs.sbatch's GATE heredoc, run as the launcher runs it."""
    import json
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s = open(os.path.join(root, "pace/pm_limbs.sbatch"), encoding="utf-8").read()
    gate = s[s.index("<<'GATE'\n") + len("<<'GATE'\n"):s.index("\nGATE\n")]
    diag = tmp_path / "cortex_diag.jsonl"
    diag.write_text("".join(json.dumps(r) + "\n" for r in rows))
    args = [str(diag), limb, "78.9", "0.5", "82", "0.75", "inherited", "independent",
            "0.25", "1.0", "512", "prev", "false", p, local, width, keep, age, policy, span, mode, channel]
    return subprocess.run([sys.executable, "-c", gate, *args], capture_output=True, text=True)


def _babi_diag(p, dropped, carried=64, n=40):
    return [{"z_e_carry_read": 1, "z_e_spliced_norm": 82.0, "z_embed_ratio": 1.0,
             "z_carry_dropout": 0.0, "z_carry_age_buckets": 0, "z_carry_xbatch_frac": 0.0,
             "z_carry_row_dropout": p, "z_carry_rowdrop_rows": dropped,
             "z_carry_rows_carried": carried if p else 0,
             "v2_replace_rate": 1.0, "v2_n_units": 2, "warm_share": 0.7,
             "warm_mean_depth": 10.0, "z_e_carried_norm": 82.0,
             "z_write_segments": 0, "z_write_local_n": 0, "z_write_width": 16} for _ in range(n)]


def test_the_limb_gate_checks_the_measured_row_drop(tmp_path):
    ok = _run_limb_gate(tmp_path, "babi_rowdrop", _babi_diag(0.5, 32))
    assert ok.returncode == 0 and "GATE PASSED" in ok.stdout, ok.stdout + ok.stderr
    assert "rows dropped 0.500" in ok.stdout
    off = _run_limb_gate(tmp_path, "babi_rowdrop", _babi_diag(0.5, 5))
    assert off.returncode == 1 and "far from carry_row_dropout" in off.stdout
    flag = _run_limb_gate(tmp_path, "babi_rowdrop", _babi_diag(0.5, 32), p="0.8")
    assert flag.returncode == 1 and "expected 0.8" in flag.stdout
    babi = _run_limb_gate(tmp_path, "babi", _babi_diag(0.5, 32))
    assert babi.returncode == 1 and "never drops rows" in babi.stdout
    assert _run_limb_gate(tmp_path, "babi", _babi_diag(0.0, 0)).returncode == 0


# -- step 5 (2026-12-17): FROM_FB limbs, novelty keep + age in the gate ----------

def test_from_fb_wires_the_step5_and_mix_limbs():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    s = open(os.path.join(root, "pace/pm_limbs.sbatch"), encoding="utf-8").read()
    assert '[ -n "$FROM_FB" ] && BRANCH_PATH="$OUT_DIR/$FB_RUN/checkpoint_$PARENT_STEP"' in s
    assert "FB_RUN=${FB_RUN:-pm-babi-fb}" in s
    assert '[ "$KEEP_NOVEL" != "0" ] && READ="$READ --cortex.v2_keep_novel $KEEP_NOVEL"' in s
    assert '[ -n "$AGE_POS" ] && READ="$READ --cortex.carry_age_pos true" ;;' in s
    assert "BABI_DATA=data/pg19fw50_babifar_train_len4096" in s
    assert "BABI_DATA=data/pg19fw50_babimix_train_len4096" in s
    assert "PACK_TASKS=qa1,qa2,qa4,qa6,qa9,qa10" in s
    assert "python tools/check_babi_pack.py --data \"$DATA_PATH\"" in s
    # FROM_FB starts the new pack fresh: only FROM_BABI keeps the parent's cursor
    assert '[ -n "$FROM_BABI" ] && CHAIN="$CHAIN --branch_keep_data_position true"' in s
    assert "FROM_FB" not in s[s.index("CHAIN=\"--branch_path"):s.index("if [ -n \"$RESUME_PATH\" ]")]
    # the knobs are refused off a FROM_FB limb, and age needs the novelty record
    assert 'echo "KEEP_NOVEL / AGE_POS / TASK_MIX / KEEP_POLICY / SPAN / BABI_SHARE are FROM_FB=1 limbs"; exit 1' in s
    # the bAbI-share limbs (2026-12-28): their own packs, checked for the share
    assert "BABI_DATA=data/pg19fw50_babishare${BABI_SHARE}_train_len4096" in s
    assert '[ -n "$BABI_SHARE" ] && PACK_WANT="--expect_frac' in s
    assert "AGE_POS=1 reads ages off the novelty buffer's record: it needs KEEP_NOVEL" in s
    assert "SPAN=4 and KEEP_POLICY=1 go together" in s


def test_the_limb_gate_checks_novelty_keep_and_its_ages(tmp_path):
    rows = _babi_diag(0.0, 0)
    novel = [dict(r, v2_keep_novel=3) for r in rows]
    ok = _run_limb_gate(tmp_path, "babi", novel, keep="3")
    assert ok.returncode == 0 and "E keeps by novelty" in ok.stdout, ok.stdout + ok.stderr
    assert _run_limb_gate(tmp_path, "babi", rows, keep="3").returncode == 1        # flag lost
    assert _run_limb_gate(tmp_path, "babi", novel).returncode == 1                 # rule without the flag
    aged = [dict(r, z_carry_age_buckets=17) for r in novel]                        # 1 + ceil(48 / 3)
    ok = _run_limb_gate(tmp_path, "babi", aged, keep="3", age="1")
    assert ok.returncode == 0 and "carry_age_pos on: [17]" in ok.stdout, ok.stdout + ok.stderr
    classes = [dict(r, z_carry_age_buckets=4) for r in novel]                      # the slot-class ages
    bad = _run_limb_gate(tmp_path, "babi", classes, keep="3", age="1")
    assert bad.returncode == 1 and "not the novelty buffer's record" in bad.stdout
    assert _run_limb_gate(tmp_path, "babi", novel, keep="3", age="1").returncode == 1   # age never on
    assert _run_limb_gate(tmp_path, "babi", aged, keep="3").returncode == 1             # age without the flag


def test_the_limb_gate_checks_the_learned_eviction_and_its_stories(tmp_path):
    rows = _babi_diag(0.0, 0)
    on = [dict(r, v2_keep_policy=1, v2_keep_only=1, e_age_mean=6.0, e_share_older_8=0.2, warm_share=0.75) for r in rows]
    ok = _run_limb_gate(tmp_path, "babi", on, policy="1", span="4")
    assert ok.returncode == 0 and "E row age 6.0" in ok.stdout, ok.stdout + ok.stderr
    assert _run_limb_gate(tmp_path, "babi", rows, policy="1").returncode == 1            # flag lost
    thawed = _run_limb_gate(tmp_path, "babi", [dict(r, v2_keep_only=0) for r in on], policy="1", span="4")
    assert thawed.returncode == 1 and "the language model was training too" in thawed.stdout
    assert _run_limb_gate(tmp_path, "babi", on).returncode == 1                          # policy without the flag
    bad = _run_limb_gate(tmp_path, "babi", [dict(r, warm_share=0.7) for r in on], policy="1", span="4")
    assert bad.returncode == 1 and "warm_story_rows never reached the loop" in bad.stdout
