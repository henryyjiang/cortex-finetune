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
