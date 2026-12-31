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
    assert '"$KEEP_POLICY" "$SPAN" "$KEEP_MODE" <<\'GATE\'' in s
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
