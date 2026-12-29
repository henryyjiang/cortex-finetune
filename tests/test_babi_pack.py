"""prepare_recall_mix.py --format babi (probe_plan_20261129 Phase 1, L1): the
generated stories parse and replay exactly as the eval reads them, and a row
keeps its length, ends in the eval's own prompt + answer, and holds the
story's facts in story order across the chunks."""
from __future__ import annotations

import os
import random
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "evals"))
sys.path.insert(0, os.path.join(REPO, "tests"))

import prepare_recall_mix as M  # noqa: E402
import diag_babilong_dissect as D  # noqa: E402
from eval_babilong import build_suffix  # noqa: E402
from test_babilong_dissect import FakeTok  # noqa: E402


@pytest.mark.parametrize("task", ["qa1", "qa2"])
def test_generated_stories_replay_to_their_answer(task):
    takes = 0
    for seed in range(300):
        rng = random.Random(seed)
        sents, q, ans, sup = M.babi_story(rng, task, rng.randint(4, 12))
        facts = D.parse_facts(" ".join(sents))
        ent = D.parse_question(task, q)
        a, support = D.world_answer(task, facts, ent)
        assert a == ans and max(support) == sup
        assert ans in D.LOCATIONS
        takes += sum(f.kind == "take" for f in facts)
    if task == "qa2":
        assert takes > 100            # qa2 really asks about carried objects


def test_story_is_deterministic_in_its_seed():
    a = M.babi_story(random.Random(5), "qa2", 8)
    b = M.babi_story(random.Random(5), "qa2", 8)
    assert a == b


def test_babi_row_layout():
    tok = FakeTok()
    filler = tok(" ".join(["word"] * 50), add_special_tokens=False).input_ids
    ids = (filler * 100)[:8 * 128 + 1]
    dists = set()
    for seed in range(40):
        rng = random.Random(seed)
        new, meta = M.babi_row(ids, rng, tok, n_chunks=8, margin=8,
                               min_facts=4, max_facts=8)
        assert len(new) == len(ids)
        text = tok.decode(new)
        # the eval's own prompt + the answer are the row's last tokens
        task = meta["task"]
        tail = build_suffix(task, "X")[:40]
        assert tail in text
        assert text.endswith(" " + meta["answer"])
        # every fact is present, in story order, before the prompt
        story = text[: text.index(build_suffix(task, "X")[:20])]
        facts = D.parse_facts(story)
        assert len(facts) == meta["n_facts"]
        dists.add(meta["distance"])
        assert 0 <= meta["distance"] <= 7
    assert len(dists) >= 3            # support facts land at several distances


def test_stale_qa1_stories_hold_an_earlier_move_to_another_room():
    for seed in range(200):
        sents, q, ans, sup = M.babi_story(random.Random(seed), "qa1", 6, stale=True)
        facts = D.parse_facts(" ".join(sents))
        ent = D.parse_question("qa1", q)
        assert any(f.kind == "move" and f.person == ent and f.target != ans
                   for f in facts[:sup])
    # qa2 ignores it, so a stale row is the old story there
    assert M.babi_story(random.Random(3), "qa2", 8, stale=True) == \
        M.babi_story(random.Random(3), "qa2", 8)


def test_far_rows_put_the_support_fact_at_least_far_d_chunks_back():
    tok = FakeTok()
    filler = tok(" ".join(["word"] * 50), add_special_tokens=False).input_ids
    ids = (filler * 100)[:8 * 128 + 1]
    dists = set()
    for seed in range(60):
        new, meta = M.babi_row(ids, random.Random(seed), tok, n_chunks=8, margin=8,
                               min_facts=4, max_facts=8, far=True)
        assert len(new) == len(ids) and meta["far"]
        assert meta["distance"] >= M.FAR_D
        dists.add(meta["distance"])
    assert dists == {5, 6, 7}


# -- task-mix pack (2026-12-17): babi_tasks.py + tools/check_babi_pack.py --------

import babi_tasks as BT  # noqa: E402
import check_babi_pack as C  # noqa: E402


@pytest.mark.parametrize("task", BT.MIX_TASKS)
def test_mix_stories_replay_to_their_answer_and_stay_balanced(task):
    answers = set()
    for seed in range(300):
        rng = random.Random(seed)
        sents, q, ans, sup = BT.story(rng, task, rng.randint(4, 12))
        facts = BT.parse(task, " ".join(sents))
        assert len(facts) == len(sents)
        a, support = BT.answer(task, facts, BT.parse_question(task, q))
        assert a == ans and max(support) == sup
        answers.add(ans)
    want = {"qa4": set(D.LOCATIONS), "qa6": {"yes", "no"}, "qa9": {"yes", "no"},
            "qa10": {"yes", "no", "maybe"}}[task]
    assert answers == want


def test_held_out_tasks_are_never_generated():
    for t in BT.HELD_OUT:
        with pytest.raises(ValueError, match="held out"):
            BT.story(random.Random(0), t, 6)


def _filler_row(tok):
    filler = tok(" ".join(["word"] * 50), add_special_tokens=False).input_ids
    return (filler * 100)[:8 * 128 + 1]


def test_the_default_task_draw_is_the_old_packs():
    tok = FakeTok()
    ids = _filler_row(tok)
    for seed in range(20):
        a = M.babi_row(ids, random.Random(seed), tok, 8, 8, 4, 8, far=seed % 2 == 0, stale=True)
        b = M.babi_row(ids, random.Random(seed), tok, 8, 8, 4, 8, far=seed % 2 == 0, stale=True,
                       tasks=("qa1", "qa2"))
        assert a == b


@pytest.mark.parametrize("tasks", [("qa1", "qa2"), ("qa1", "qa2") + BT.MIX_TASKS])
def test_the_pack_check_reads_back_what_the_generator_wrote(tasks):
    tok = FakeTok()
    ids = _filler_row(tok)
    metas, seen = [], set()
    for seed in range(120):
        far, stale = seed % 2 == 0, seed % 4 != 3
        new, meta = M.babi_row(ids, random.Random(seed), tok, 8, 8, 4, 8, far=far,
                               stale=stale, tasks=tasks)
        got = C.row_meta(new, tok, n_chunks=8)
        assert got["ok"] and got["task"] == meta["task"] and got["answer"] == meta["answer"]
        assert got["distance"] == meta["distance"]
        # forced rows must read far / stale; a natural row can be either too
        if meta["far"]:
            assert got["far"]
        if meta["stale"]:
            assert got["stale"]
        metas.append(got)
        seen.add(meta["task"])
    assert seen == set(tasks)
    s = C.summarize(metas)
    assert s["ok"] == 1.0 and 0.5 <= s["far"] < 0.6
    assert C.verdict(s, expect_far=0.5, expect_stale=0.75, tasks=tasks, tol=0.1) == []
    assert C.verdict(s, expect_far=0.9)                    # a wrong far share fails
    assert C.verdict(s, tasks=("qa1",))                    # the wrong task set fails


def test_the_pack_check_flags_a_held_out_task_in_a_training_row():
    from eval_babilong import build_suffix
    tok = FakeTok()
    ids = _filler_row(tok)
    probe = tok(build_suffix("qa8", "What is Mary carrying?") + " nothing",
                add_special_tokens=False).input_ids
    got = C.row_meta(ids[:len(ids) - len(probe)] + probe, tok)
    assert got["task"] == "qa8" and not got["ok"]
    assert C.verdict(C.summarize([got]), tasks=("qa1", "qa2"))


def test_the_pack_check_reads_a_share_pack():
    # BABI_SHARE (2026-12-28): a quarter of rows asked, task shares among them
    tok = FakeTok()
    ids = _filler_row(tok)
    metas = [C.row_meta(M.babi_row(ids, random.Random(s), tok, 8, 8, 4, 8, tasks=("qa1", "qa2"))[0], tok)
             if s % 4 == 0 else C.row_meta(ids, tok) for s in range(800)]
    s = C.summarize(metas)
    assert s["asked"] == 0.25 and s["ok"] == 1.0
    assert C.verdict(s, tasks=("qa1", "qa2"), expect_frac=0.25, tol=0.1) == []
    assert C.verdict(s, expect_frac=1.0)                   # the wrong share fails
    plain = C.summarize([C.row_meta(ids, tok)] * 20)
    assert C.verdict(plain, expect_frac=0.0) == [] and C.verdict(plain, expect_frac=0.25)
