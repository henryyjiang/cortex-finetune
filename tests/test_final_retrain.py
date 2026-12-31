"""The final retrain (plan_20261230 Part 1, 2026-12-31): ladder E eviction inside
the TRAINING forward, the parent's optimizer moments at a branch, and the launcher
wiring for R1-R4 (v2_long + pm_limbs).  The zero-update check before R1."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import types

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))


def _read(p):
    return open(os.path.join(REPO, p), encoding="utf-8").read()


# ---- ladder in a training chain ---------------------------------------------

def _ladder_raven():
    from test_cortex_eval import VOCAB, _build_raven
    torch.manual_seed(1234)
    m = _build_raven(use_memory=True, memory_slots=0, accum_vecs=16, latent_carry=True,
                     eos_token_id=VOCAB - 1, prefix_memory="gated_v2", gate_slots=64,
                     gate_route="ring", gate_init="zero", gate_fill="grow",
                     v2_pairing="independent", v2_keep_novel=3, v2_keep_novel_mode="ladder")
    return m, VOCAB


def test_ladder_trains_in_a_chain_and_holds_rows_past_the_ladder():
    from cortex_memory.buffers import LADDER_SEATS
    m, vocab = _ladder_raven()
    m.train()
    buf = m.cortex.prefix
    assert buf.keep_ranked and buf.keep_mode == "ladder"
    torch.manual_seed(0)
    n = 14                                       # 14 x 16 writes into 64 rows
    ids = torch.randint(0, vocab - 2, (2, 16 * n))
    st, loss = None, 0.0
    for x in torch.chunk(ids, n, dim=1):
        out = m(input_ids=x.contiguous(), labels=x.contiguous(),
                num_steps=torch.tensor([2, 1]), m_cross_in=st, return_m_cross=True)
        st, loss = out["m_cross"], loss + out["loss"]
    loss.backward()
    assert torch.isfinite(loss) and st.shape[1] == 64
    assert buf.score_heads[1].weight.grad is not None          # Z still learns its keep
    age = buf._e_age
    assert age.shape == (2, 64)
    for lane in range(2):                                        # the guaranteed seats, per lane
        a = age[lane].tolist()
        for k, seats in enumerate(LADDER_SEATS, start=1):
            assert a.count(k) >= seats, (lane, k, a.count(k), seats)
    assert int(age.max()) > len(LADDER_SEATS)                    # contested seats reach past age 9


def test_the_ranked_rule_persists_onto_the_model_config():
    # the bug this build fixed: train.py copied v2_keep_novel but not the mode, so a
    # --cortex.v2_keep_novel_mode ladder run would have trained novel3
    tp = _read("train.py")
    i = tp.index('    if cfg.cortex["use_memory"]:')
    blk = tp[i:tp.index("setattr(config, _k, cfg.cortex[_k])", i)]
    for k in ("v2_keep_novel_mode", "v2_keep_novel_alpha", "v2_keep_novel_min_new"):
        assert f'"{k}"' in blk, k
    assert 'cortex_diag_row["v2_keep_mode"] = KEEP_MODES.index(_pre.keep_mode)' in tp


# ---- branch_keep_optimizer ----------------------------------------------------

def _load_checkpoint():
    src = _read("train.py")
    i = src.index("def load_checkpoint(state, cfg, device")
    ns = {"torch": torch, "is_main_process": lambda: True,
          "get_unwrapped_model": lambda s: s["model"]}
    exec(src[i:src.index("\ndef ", i + 1)], ns)
    return ns["load_checkpoint"]


def _cfg(path, keep):
    off = {"turn_on": False}
    return types.SimpleNamespace(branch_path=path, resume_path=None, branch_keep_optimizer=keep,
                                 train_read_only=False, ignore_past_scheduler=True,
                                 mean_recurrence_schedule=off, mean_backprop_depth_schedule=off,
                                 is_parquet_dataset=False, ignore_past_parquet_dataset=False,
                                 branch_keep_data_position=False, reset_dataset_position=False,
                                 preprocessed_data_path="x")


def _state(model, lr):
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    return {"model": model, "optimizer": opt, "scheduler": sch, "distributed": False}


def _parent(tmp_path, model):
    st = _state(model, 0.1)
    for _ in range(3):
        st["optimizer"].zero_grad()
        model(torch.randn(4, 3)).sum().backward()
        st["optimizer"].step()
    os.makedirs(tmp_path / "p", exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": st["optimizer"].state_dict(),
                "scheduler": st["scheduler"].state_dict(), "rng_state": torch.get_rng_state(),
                "cuda_rng_state": [], "agg_vars_dict": {"data_start_step": 9, "optimizer_step": 3}},
               tmp_path / "p" / "chkpt.pt")
    return st["optimizer"].state_dict()


def test_a_branch_can_keep_the_parents_moments_at_its_own_lr(tmp_path):
    torch.manual_seed(0)
    saved = _parent(tmp_path, torch.nn.Linear(3, 2))
    child = _state(torch.nn.Linear(3, 2), 0.01)
    agg = _load_checkpoint()(child, _cfg(str(tmp_path / "p"), True), "cpu", branch=True)
    got = child["optimizer"].state_dict()
    for k, v in saved["state"].items():
        assert torch.equal(got["state"][k]["exp_avg"], v["exp_avg"])
    assert [g["lr"] for g in child["optimizer"].param_groups] == [0.01]
    assert agg["data_start_step"] == 1                          # a branch still reads its pack from row 0


def test_without_the_flag_a_branch_starts_fresh_moments(tmp_path):
    torch.manual_seed(0)
    _parent(tmp_path, torch.nn.Linear(3, 2))
    child = _state(torch.nn.Linear(3, 2), 0.01)
    _load_checkpoint()(child, _cfg(str(tmp_path / "p"), False), "cpu", branch=True)
    assert not child["optimizer"].state_dict()["state"]


def test_keeping_moments_refuses_a_grown_param_set(tmp_path):
    class Grown(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 2)
            self.cortex = torch.nn.Linear(2, 2)                  # a new memory param
    torch.manual_seed(0)
    parent = Grown()
    _parent(tmp_path, parent.lin)
    sd = torch.load(tmp_path / "p" / "chkpt.pt")
    sd["model"] = {f"lin.{k}": v for k, v in sd["model"].items()}
    torch.save(sd, tmp_path / "p" / "chkpt.pt")
    child = _state(Grown(), 0.01)
    with pytest.raises(RuntimeError, match="identical param set"):
        _load_checkpoint()(child, _cfg(str(tmp_path / "p"), True), "cpu", branch=True)


# ---- launchers -------------------------------------------------------------------

def test_v2_long_runs_r1_as_limb_8_and_r4_as_the_text_control():
    w, s = _read("pace/v2_long.sbatch"), _read("pace/pm_limbs.sbatch")
    limbs = re.search(r"^LIMBS=\((.*)\)$", s, re.M).group(1).split()
    assert limbs[15] == "ctltext" and limbs[8] == "v2capwarm"
    assert "SLURM_ARRAY_TASK_ID=15" in w and 'RUN_SUFFIX=""' in w
    # the control is a control: no memory flags, no gate on cortex diagnostics
    assert re.search(r'\[ "\$LIMB" = "ctltext" \]; then\n    ARM_ARGS="--cortex.use_memory false"', s)
    assert "recall_ctrl|babi_ctrl|ctltext) PARENT_RUN=c-chunked; MICRO_BS=1" in s
    assert "recall_ctrl|babi_ctrl|ctltext) exit $RC" in s


def test_keep_mode_reaches_both_limbs_and_the_gate_checks_it():
    s = _read("pace/pm_limbs.sbatch")
    assert 'READ="$READ --cortex.v2_keep_novel_mode $KEEP_MODE"' in s
    assert '[ "$LIMB" = "v2capwarm" ] && READ="$READ --cortex.v2_keep_novel $KEEP_NOVEL"' in s
    assert "KEEP_NOVEL=3                      # the rule's on switch" in s
    assert '"$KEEP_POLICY" "$SPAN" "$KEEP_MODE" "$CHANNEL" <<\'GATE\'' in s
    assert 'want_km = {"ladder": 1, "rr": 2, "global": 3}' in s
    from cortex_memory.buffers import KEEP_MODES
    assert [KEEP_MODES.index(m) for m in ("ladder", "rr", "global")] == [1, 2, 3]


def test_the_task_runs_branch_the_new_parents_with_their_moments_and_switch_packs():
    s = _read("pace/pm_limbs.sbatch")
    assert 'BRANCH_PATH="$OUT_DIR/$REPLACE2_RUN/checkpoint_$PARENT_STEP"' in s
    assert 'BRANCH_PATH="$OUT_DIR/$CTLTEXT_RUN/checkpoint_$PARENT_STEP"' in s
    assert '[ -n "$TASK2" ] && CHAIN="$CHAIN --branch_keep_optimizer true"' in s
    assert "TEXT_DATA=${TEXT_DATA:-data/pg19fw50_babishare0_train_len4096}" in s
    assert 'train_link "$DATA_PATH" "$SWITCH_STEP" "$CHAIN"' in s
    assert 'train_link "$TEXT_DATA" "$STOP_AT_STEP" "$CHAIN"' in s
    assert "--reset_dataset_position true" in s
    # train_link must carry the stop and the pack it was given, not the globals
    fn = s[s.index("train_link() {"):s.index("\n}\n", s.index("train_link() {"))]
    assert "--preprocessed_data_path $1 " in fn and "--stop_at_step $2 " in fn and "    $3" in fn
    assert "$DATA_PATH" not in fn and "$STOP_AT_STEP" not in fn


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_the_launchers_parse():
    for p in ("pace/pm_limbs.sbatch", "pace/v2_long.sbatch"):
        subprocess.run([shutil.which("bash"), "-n", os.path.join(REPO, p)], check=True)


def test_the_gate_proves_the_rule_from_the_measured_diag(tmp_path):
    from test_phase1_flags import _babi_diag, _run_limb_gate
    rows = [{**r, "v2_keep_novel": 3, "v2_keep_mode": 1, "e_age_max": 14.0}
            for r in _babi_diag(0.0, 0)]
    ok = _run_limb_gate(tmp_path, "babi", rows, keep="3", mode="ladder")
    assert ok.returncode == 0 and "E eviction ladder: oldest E row up to 14 chunks" in ok.stdout, ok.stdout + ok.stderr
    novel3 = [{k: v for k, v in r.items() if k != "v2_keep_mode"} for r in rows]
    bad = _run_limb_gate(tmp_path, "babi", novel3, keep="3", mode="ladder")
    assert bad.returncode == 1 and "the rule never reached the buffer" in bad.stdout
    assert _run_limb_gate(tmp_path, "babi", rows, keep="3", mode="rr").returncode == 1
    stray = _run_limb_gate(tmp_path, "babi", rows, keep="3")
    assert stray.returncode == 1 and "without KEEP_MODE" in stray.stdout


# ---- stage 3: the read-out (2026-12-31) -------------------------------------------

def _readout():
    return _read("pace/pm_limb_readout.sbatch")


def _wsets(tmp_path, rows):
    """The read-out's buffer rebuild from the diag, run as the read-out runs it."""
    import json
    s = _readout()
    i = s.index('WSETS=$(python - "cortex-pm/$LIMB_RUN/cortex_diag.jsonl" <<\'CHECK\'\n')
    i = s.index("\n", i) + 1
    src = s[i:s.index("\nCHECK\n", i)]
    diag = tmp_path / "cortex_diag.jsonl"
    diag.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return subprocess.run([sys.executable, "-c", src, str(diag)], capture_output=True, text=True)


def test_the_readout_rebuilds_a_ladder_run_as_ladder(tmp_path):
    from cortex_memory.buffers import KEEP_MODES
    assert "('novel', 'ladder', 'rr', 'global')" in _readout() and KEEP_MODES == ("novel", "ladder", "rr", "global")
    out = _wsets(tmp_path, [{"v2_keep_novel": 3, "v2_keep_mode": 1}] * 3)
    assert out.returncode == 0, out.stderr
    assert "--set v2_keep_novel=3" in out.stdout and "--set v2_keep_novel_mode=ladder" in out.stdout
    novel3 = _wsets(tmp_path, [{"v2_keep_novel": 3}] * 3)                 # -farnovel: unchanged
    assert novel3.returncode == 0 and "v2_keep_novel_mode" not in novel3.stdout
    mixed = _wsets(tmp_path, [{"v2_keep_novel": 3, "v2_keep_mode": 1}, {"v2_keep_novel": 3, "v2_keep_mode": 2}])
    assert mixed.returncode != 0 and "changed mid-run" in mixed.stderr


def test_eviction_baselines_do_not_inherit_the_trained_rule():
    s = _readout()
    assert 'NSETS="--set v2_keep_novel=${NOVEL_K:-3} --set v2_keep_novel_mode=novel"' in s
    assert 'NSETS="--set v2_keep_novel=0 --set v2_keep_novel_mode=novel --set v2_keep_policy=true' in s
    # RULE appends after the reset, and the probe line puts NSETS after SETS: later --set wins
    assert 'ladder) NSETS="$NSETS --set v2_keep_novel_mode=ladder"' in s
    assert "$SETS $NSETS" in s


def test_gsm8k_only_runs_on_any_limb_and_probe_only_on_babi():
    s = _readout()
    i = s.index('if [ "${GSM8K_ONLY:-}" = "1" ]; then')
    blk = s[i:s.index("\nfi\n", i)]
    assert "evals/eval_gsm8k.py" in blk and "$SETS" in blk and '"$RES/gsm8k"' in blk
    assert "case" not in blk                                          # no limb guard
    assert i < s.index('if [ -n "$IS_BABI" ] || [ "$LIMB" = "babi_ctrl" ]; then')   # before the babi battery exits
    assert "case \"$LIMB\" in v2capwarm|babi|ref_cortex) ;;" in s


def test_val_nll_skips_eos_padded_rows(tmp_path, monkeypatch):
    import importlib.util
    import json
    from datasets import Dataset
    full, pad = [1] * 64, [1] * 40 + [0] * 24
    Dataset.from_dict({"input_ids": [list(range(64))] * 3,
                       "attention_mask": [full, pad, full]}).save_to_disk(str(tmp_path / "pack"))
    spec = importlib.util.spec_from_file_location("evnll", os.path.join(REPO, "evals", "eval_val_nll.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    model = types.SimpleNamespace(config=types.SimpleNamespace(vocab_size=100))
    monkeypatch.setattr(m, "load_checkpoint", lambda *a, **k: (model, None))
    monkeypatch.setattr(m, "chain_nll", lambda *a, **k: ([1.0] * 8, 1.0))
    out = tmp_path / "v.json"
    monkeypatch.setattr(sys, "argv", ["x", "--model_name", "m", "--data", str(tmp_path / "pack"),
                                      "--T", "8", "--boot", "10", "--out", str(out)])
    m.main()
    rec = json.load(open(out))
    assert [r["row"] for r in rec["per_sample"]] == [0, 2]
    assert rec["config"]["padded_rows_skipped"] == 1


def test_horizon_skips_padded_rows_and_padded_donors():
    s = _read("evals/eval_influence_horizon.py")
    assert 'or 0 not in ds[si]["attention_mask"]]' in s
    assert "donor_row = rows[(k_row + 1) % len(rows)]" in s


def test_the_final_battery_read_pairs_every_benchmark(tmp_path, capsys):
    import json
    sys.path.insert(0, os.path.join(REPO, "tools"))
    import read_final_battery as rf

    def res(name, acc_shift):
        d = tmp_path / name
        for sub in ("mc", "gsm8k", "babilong", "longmemeval"):
            os.makedirs(d / sub)
        rows = [{"row": i, "nll": 2.0 + acc_shift, "per_chunk": [2.1 + acc_shift] + [2.0] * 7} for i in range(5)]
        json.dump({"label": name, "config": {"padded_rows_skipped": 2}, "per_sample": rows},
                  open(d / "val_nll_pg19.json", "w"))
        mc = [{"idx": i, "correct": (i + (acc_shift > 0)) % 2 == 0} for i in range(10)]
        json.dump({"piqa": mc}, open(d / "mc" / "records.json", "w"))
        json.dump(mc, open(d / "gsm8k" / "records.json", "w"))
        bl = [{"id": f"qa1/1k/{i}", "task": "qa1", "bucket": "1k", "correct": i < 3 + (acc_shift < 0),
               "gold": "a", "candidates": ["a", "b"], "cand_nll": [1, 2], "gold_in_final_window": i % 2 == 0,
               "in_window_rule": "story"} for i in range(6)]
        open(d / "babilong" / "records.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in bl))
        open(d / "longmemeval" / "records.jsonl", "w").write("".join(json.dumps({**r, "id": f"q{i}"}) + "\n" for i, r in enumerate(bl)))
        return d

    c, k = res("cortex", -0.1), res("control", 0.0)
    monkeypatch_argv = ["x", "--cortex", str(c), "--control", str(k), "--bootstrap", "50"]
    old, sys.argv = sys.argv, monkeypatch_argv
    try:
        assert rf.main() == 0
    finally:
        sys.argv = old
    out = capsys.readouterr().out
    assert "chunk 1 (the tax)" in out and "diff -0.1000" in out
    assert "piqa" in out and "McNemar" in out and "gsm8k" in out
    assert "qa1 OUT of window" in out and "-- pmi" not in out.split("== longmemeval")[1]
    assert "padded rows skipped 2" in out


# ---- Tier 3: channel runs, recall / interp read-outs, more book swaps (2026-12-31) --

def test_a_channel_run_turns_off_exactly_one_read():
    s = _read("pace/pm_limbs.sbatch")
    assert 'READ=${READ/--cortex.latent_carry_read true/--cortex.latent_carry_read false}' in s
    assert 'READ=${READ/--cortex.e_carry_read true/--cortex.e_carry_read false}' in s
    assert 'CHANNEL is for the final task run (FROM_REPLACE2=1)' in s
    assert "${CHANNEL:+,CHANNEL=$CHANNEL}" in s                       # rides the next link
    # the substitution hits the babi READ string (a typo there would be a silent both-on run)
    i = s.index("v2capwarm|babi|babi_age|babi_xb|babi_distill|babi_rowdrop) READ=")
    line = s[i:s.index("\n", i)]
    assert "--cortex.e_carry_read true --cortex.latent_carry_read true" in line


def test_the_gate_checks_the_channel_from_the_measured_diag(tmp_path):
    from test_phase1_flags import _babi_diag, _run_limb_gate
    base = [{**r, "v2_keep_novel": 3, "v2_keep_mode": 1, "e_age_max": 14.0} for r in _babi_diag(0.0, 0)]
    eonly = [{**r, "z_embed_ratio": 0.0} for r in base]
    zonly = [{**r, "z_e_carry_read": 0, "z_e_spliced_norm": 0.0} for r in base]
    for ch, good in (("eonly", eonly), ("zonly", zonly)):
        ok = _run_limb_gate(tmp_path, "babi", good, keep="3", mode="ladder", channel=ch)
        assert ok.returncode == 0 and "GATE PASSED" in ok.stdout, ch + ok.stdout + ok.stderr
        bad = _run_limb_gate(tmp_path, "babi", base, keep="3", mode="ladder", channel=ch)
        assert bad.returncode == 1, ch                                 # both channels read: refused
    assert _run_limb_gate(tmp_path, "babi", zonly, keep="3", mode="ladder").returncode == 1


def test_the_readout_keeps_a_trained_off_channel_off(tmp_path):
    out = _wsets(tmp_path, [{"z_carry_read": 0, "z_e_carry_read": 1}] * 3)
    assert out.returncode == 0 and out.stdout.split() == ["--set", "latent_carry_read=false"]
    out = _wsets(tmp_path, [{"z_carry_read": 1, "z_e_carry_read": 0}] * 3)
    assert out.stdout.split() == ["--set", "e_carry_read=false"]
    assert _wsets(tmp_path, [{"z_carry_read": 1, "z_e_carry_read": 1}] * 3).stdout.strip() == ""
    assert _wsets(tmp_path, [{"z_carry_read": 1}, {"z_carry_read": 0}]).returncode != 0


def test_recall_only_and_interp_run_on_the_rebuilt_sets():
    s = _readout()
    for flag, tool, out in (("RECALL_ONLY", "evals/score_recall_probe.py", '"$RES/recall"'),
                            ("INTERP", "evals/diag_memory_interp.py", '"$RES/$IOUT"')):
        i = s.index(f'if [ "${{{flag}:-}}" = "1" ]; then')
        blk = s[i:s.index("\nfi\n", i)]
        assert tool in blk and "$SETS" in blk and out in blk, flag
        assert i < s.index('if [ -n "$IS_BABI" ] || [ "$LIMB" = "babi_ctrl" ]; then')
    i = s.index('if [ "${INTERP:-}" = "1" ]; then')
    blk = s[i:s.index("\nfi\n", i)]
    assert "--steer_demo" in blk and "IOUT=interp_zloop; IFLAG=\"--z_loop\"; IPARTS=B,F" in blk


def test_the_steer_demo_reads_three_pairs_and_keeps_the_royal_sea_keys(monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("dmi", os.path.join(REPO, "evals", "diag_memory_interp.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.STEER_PAIRS == (("royalty", "sea"), ("war", "farm"), ("church", "court"))
    assert all(n in m.STEER_PASSAGES for p in m.STEER_PAIRS for n in p)
    seen = []

    def fake(model, buf, tok, form_long, vocab_text, num_steps, device, seed, A, B, *a):
        seen.append((A, B, seed))
        return {"note": "n", f"{A}_over_{B}": [], f"{B}_over_{A}": [], "theme_gap_full_carry": 0.0, "z_only": {}}
    monkeypatch.setattr(m, "_steer_pair", fake)
    out = m.steer_demo(None, None, None, None, None, 8, "cpu", 7)
    assert [x[:2] for x in seen] == list(m.STEER_PAIRS) and {x[2] for x in seen} == {7}
    # collect_numbers reads these four at the top level
    assert {"royalty_over_sea", "sea_over_royalty", "theme_gap_full_carry", "z_only"} <= set(out)
    assert set(out["pairs"]) == {"royalty_vs_sea", "war_vs_farm", "church_vs_court"}
