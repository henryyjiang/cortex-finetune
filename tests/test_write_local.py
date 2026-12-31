"""Segment-local write slots (cortex_memory/write_local.py, 2026-12-11)."""
from __future__ import annotations

import os
import sys

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cortex_memory.write_local import (  # noqa: E402
    segment_bounds, slot_segments, token_segment, write_mask)


def test_slot_segments_put_local_slots_first_and_global_last():
    assert slot_segments(16, 4, 4) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3] + [None] * 4
    assert slot_segments(4, 2, 0) == [0, 0, 1, 1]
    for bad in ((16, 1, 4), (16, 5, 4), (4, 4, 2)):
        with pytest.raises(ValueError, match="write_segments"):
            slot_segments(*bad)


def test_segment_bounds_cover_the_chunk_with_a_clipped_margin():
    assert segment_bounds(512, 4, 0) == [(0, 128), (128, 256), (256, 384), (384, 512)]
    assert segment_bounds(512, 4, 16) == [(0, 144), (112, 272), (240, 400), (368, 512)]
    assert [token_segment(p, 512, 4) for p in (0, 127.5, 128, 511, 600)] == [0, 0, 1, 3, 3]


def test_the_mask_restricts_only_the_local_summary_rows():
    segs = [0, 0, 1, 1, None]
    nc, L = 3, 8
    m = write_mask(nc, L, segs, margin=0)
    S = nc + L + len(segs)
    causal = torch.ones(S, S, dtype=torch.bool).tril()
    assert torch.equal(m[:nc + L], causal[:nc + L])          # carry + tokens untouched
    assert torch.equal(m[-1], causal[-1])                    # the global slot sees all
    r0 = nc + L
    want = torch.zeros(S, dtype=torch.bool)
    want[:nc] = True                                         # the carry
    want[nc + 4:nc + 8] = True                               # segment 1's tokens
    want[r0 + 2] = want[r0 + 3] = True                       # its own segment's slots
    assert torch.equal(m[r0 + 3], want)
    assert not m[r0 + 2, r0 + 3]                             # still causal among slots


# -- through a tiny real raven ---------------------------------------------------

def _raven(**kw):
    from test_cortex_eval import VOCAB, _build_raven
    torch.manual_seed(1234)
    flags = dict(use_memory=True, memory_slots=0, accum_vecs=4, latent_carry=True,
                 eos_token_id=VOCAB - 1, prefix_memory="gated_v2", gate_slots=16,
                 gate_route="ring", gate_init="zero", gate_fill="grow")
    flags.update(kw)
    return _build_raven(**flags), VOCAB


def _write(m, ids, carry=None):
    torch.manual_seed(7)                     # the loop's s0 draw
    out = m(input_ids=ids, num_steps=torch.tensor([2, 0]), m_cross_in=carry,
            return_m_cross=True)
    return out["m_cross"]


def test_a_local_row_ignores_tokens_outside_its_segment():
    m, vocab = _raven(write_segments=2, write_global=2, write_margin=0)
    torch.manual_seed(0)
    ids = torch.randint(0, vocab - 2, (1, 16))
    first = _write(m, ids)
    ids2 = ids.clone()
    ids2[0, 10:14] = (ids2[0, 10:14] + 1) % (vocab - 2)      # segment 1 only
    with torch.no_grad():
        for carry in (None, first):
            a, b = _write(m, ids, carry), _write(m, ids2, carry)
            # slots [0, 1, None, None]: slot 0 is segment 0, slot 1 segment 1
            new_a, new_b = a[:, -4:], b[:, -4:]              # this chunk's 4 rows (E|Z)
            assert torch.equal(new_a[:, 0], new_b[:, 0]), \
                "the segment-0 row moved when only segment 1 changed"
            for j in (1, 2, 3):                              # segment 1 and both globals
                assert not torch.allclose(new_a[:, j], new_b[:, j], atol=1e-6)
    assert m.cortex._write_local_n > 0


def test_without_write_segments_nothing_changes():
    m, vocab = _raven()
    torch.manual_seed(0)
    ids = torch.randint(0, vocab - 2, (1, 16))
    with torch.no_grad():
        _write(m, ids)
    assert m.cortex._write_mask is None and m.cortex._write_local_n == 0


def test_write_segments_refuses_a_split_it_cannot_make():
    with pytest.raises(ValueError, match="write_segments"):
        _raven(write_segments=3, write_global=2, _expect_value_error=True)


# -- the row-anatomy measurement (evals/row_anatomy.py) ------------------------

def test_group_slots_follow_the_local_map():
    sys.path.insert(0, os.path.join(REPO, "evals"))
    from row_anatomy import group_slots
    g = group_slots(16, 4, 4, seg=1)
    assert g == {"own": [3, 4, 5], "other": [9, 10, 11],
                 "global": [12, 13, 14, 15], "own_global": [3, 4, 5, 12, 13, 14, 15]}
    assert group_slots(4, 2, 0, seg=0) == {"own": [0, 1], "other": [2, 3]}
    assert group_slots(4, 4, 4, seg=0) is None             # 4 rows cannot split 4 + 4


def test_anatomy_end_to_end_on_the_stub(tmp_path, monkeypatch, capsys):
    import json
    sys.path.insert(0, os.path.join(REPO, "evals"))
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
    out, W = tmp_path / "fp", _StubModel.WV
    assert F.main(["--model_name", "stub", "--checkpoint", "stub/chkpt.pt",
                   "--lengths", "1k", "2k", "--max_items", "15", "--folds", "3",
                   "--boot", "50", "--restore", str(W), "--restore_groups", "2", "2",
                   "--anatomy", "--out_dir", str(out)]) == 0
    res = json.loads((out / "results.json").read_text())
    a = res["anatomy"]
    assert a["W"] == W and sum(a["fact_seg_counts"]) == a["n_items"]
    assert set(a["within_write"]) == {"e", "z"}
    for ch in ("e", "z"):
        acc = a["slot_by_segment"][ch]["acc"]
        assert len(acc) == W and all(len(r) == 2 for r in acc)
        assert "local_own_minus_other" in a["slot_by_segment"][ch]
    assert "write_attn" not in a                           # the stub has no attention
    assert set(a["coverage"]["R"]) == {"own", "other", "global", "own_global"}
    items = [json.loads(l) for l in (out / "items.jsonl").read_text().splitlines()]
    for it in items:
        assert it["fact_seg"] in (0, 1) and 0 <= it["fact_frac"] <= 1
        g = it["restore"]["groups"]
        assert g["own"]["slots"] == [it["fact_seg"]]
        assert g["other"]["slots"] == [1 - it["fact_seg"]]
    assert "row anatomy" in capsys.readouterr().out


# -- launchers (pace/pm_limbs.sbatch, pace/pm_limb_readout.sbatch) --------------

def _read(p):
    return open(os.path.join(REPO, p), encoding="utf-8").read()


def test_pm_limbs_wires_both_stage2_writes_onto_babi_only():
    s = _read("pace/pm_limbs.sbatch")
    assert ('[ -n "$WRITE_LOCAL" ] && READ="$READ --cortex.write_segments 4 '
            '--cortex.write_global 4 --cortex.write_margin 16"') in s
    assert ('READ="$READ --cortex.accum_vecs $WRITE_W --cortex.accum_max '
            '$(( WRITE_W * CROSS_CHUNKS ))"') in s
    assert 'SLICED="${BRANCH_PATH}_w$WRITE_W"' in s
    assert '--dst "$SLICED" --n_vec "$WRITE_W"' in s
    # the slice comes after FROM_BABI has pointed BRANCH_PATH at pm-babi
    assert s.index('BRANCH_PATH="$OUT_DIR/pm-babi/checkpoint_$PARENT_STEP"') < s.index('SLICED=')
    assert "WRITE_LOCAL / WRITE_W are babi limbs with FROM_BABI=1" in s


def test_the_gate_checks_the_measured_write(tmp_path):
    from test_phase1_flags import _babi_diag, _run_limb_gate
    rows = _babi_diag(0.0, 0)
    assert _run_limb_gate(tmp_path, "babi", rows).returncode == 0
    local = [dict(r, z_write_segments=4, z_write_local_n=100 + i) for i, r in enumerate(rows)]
    ok = _run_limb_gate(tmp_path, "babi", local, local="1")
    assert ok.returncode == 0 and "local write mask applied" in ok.stdout, ok.stdout + ok.stderr
    stale = [dict(r, z_write_segments=4) for r in rows]        # an old modeling snapshot
    bad = _run_limb_gate(tmp_path, "babi", stale, local="1")
    assert bad.returncode == 1 and "predates write_attn_mask" in bad.stdout
    assert _run_limb_gate(tmp_path, "babi", local).returncode == 1   # mask without the flag
    w4 = [dict(r, z_write_width=4) for r in rows]
    assert _run_limb_gate(tmp_path, "babi", w4, width="4").returncode == 0
    wrong = _run_limb_gate(tmp_path, "babi", rows, width="4")
    assert wrong.returncode == 1 and "expected {4}" in wrong.stdout


def _wsets(tmp_path, rows):
    import json
    import subprocess
    r = _read("pace/pm_limb_readout.sbatch")
    i = r.index("WSETS=$(python - ")
    code = r[r.index("<<'CHECK'\n", i) + len("<<'CHECK'\n"):r.index("\nCHECK\n", i)]
    diag = tmp_path / "d.jsonl"
    diag.write_text("".join(json.dumps(x) + "\n" for x in rows))
    return subprocess.run([sys.executable, "-c", code, str(diag)], capture_output=True, text=True)


def test_the_readout_rebuilds_the_write_from_the_diag(tmp_path):
    assert _wsets(tmp_path, [{"step": 1}]).stdout.strip() == ""            # pre-stage-2 diag
    assert _wsets(tmp_path, [{"z_write_width": 16, "z_write_segments": 0}]).stdout.strip() == ""
    assert _wsets(tmp_path, [{"z_write_width": 4, "z_write_segments": 0}]).stdout.strip() \
        == "--set accum_vecs=4"
    assert _wsets(tmp_path, [{"z_write_width": 16, "z_write_segments": 4}]).stdout.strip() \
        == "--set write_segments=4 --set write_global=4 --set write_margin=16"
    assert _wsets(tmp_path, [{"z_write_width": 4}, {"z_write_width": 16}]).returncode == 1
    # step 5 (2026-12-17): novelty keep and its ages come back from the diag
    assert _wsets(tmp_path, [{"v2_keep_novel": 0, "z_carry_age_buckets": 0}]).stdout.strip() == ""
    assert _wsets(tmp_path, [{"v2_keep_novel": 3}]).stdout.strip() == "--set v2_keep_novel=3"
    assert _wsets(tmp_path, [{"v2_keep_novel": 3, "z_carry_age_buckets": 17}]).stdout.strip() \
        == "--set v2_keep_novel=3 --set carry_age_pos=true"
    assert _wsets(tmp_path, [{"v2_keep_novel": 3}, {"v2_keep_novel": 4}]).returncode == 1
    r = _read("pace/pm_limb_readout.sbatch")
    i = r.index('if [ "${NOVEL:-}" = "1" ] || [ "${FAR:-}" = "1" ]; then')
    blk = r[i:r.index("exit $RC_ALL", i)]
    assert 'NOUT="$RES/far"' in blk and "one read-out per job" in blk
    # the learned eviction before any training: the only read-out that may miss keys
    # (2026-12-31: it resets a trained ranked rule first, test_final_retrain.py)
    assert 'NSETS="--set v2_keep_novel=0 --set v2_keep_novel_mode=novel --set v2_keep_policy=true --allow_key_mismatch"' in blk
    assert r.count("--allow_key_mismatch") == 1
    i = r.index('if [ "${ANATOMY:-}" = "1" ]')
    assert i < r.index('step "val NLL pg19"')
    blk = r[i:r.index("exit $RC_ALL", i)]
    assert "--anatomy" in blk and "--restore_groups ${ANATOMY_GROUPS:-4 4}" in blk
    assert '"$RES/anatomy"' in blk
