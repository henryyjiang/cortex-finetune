"""Generated bAbI qa4 / qa6 / qa9 / qa10 stories for the task-mix pack
(2026-12-17, long-term plan problem 4; Henry chose the held-out family).

prepare_recall_mix --babi_tasks trains on qa1 qa2 (babi_story, the dissect's
parser) plus these four.  qa3 and the possession family qa5 / qa7 / qa8 are
NEVER generated: they are the held-out transfer read (stage1_reading Q12).
Wording, names and places are the eval's own (eval_babilong.TASK_DEMOS, checked
on BABILong 0k 2026-12-14; qa10's people and places as in the transfer
read-out's questions).

Each task is parse -> replay.  A generated story is re-parsed and replayed
before it is returned, and tools/check_babi_pack.py replays a built pack's rows
with the same functions, so the generator and the check cannot drift apart.
"""
from __future__ import annotations

import os
import random
import re
import sys
from collections import namedtuple

_EV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evals")
if _EV not in sys.path:
    sys.path.insert(0, _EV)
import diag_babilong_dissect as D  # noqa: E402

MIX_TASKS = ("qa4", "qa6", "qa9", "qa10")
HELD_OUT = ("qa3", "qa5", "qa7", "qa8")
DIRS = ("north", "south", "east", "west")
_OPP = {"north": "south", "south": "north", "east": "west", "west": "east"}
_STEP = {"north": (0, 1), "south": (0, -1), "east": (1, 0), "west": (-1, 0)}
QA10_NAMES = ("Bill", "Fred", "Julie", "Mary")
QA10_LOCS = ("bedroom", "cinema", "kitchen", "office", "park", "school")

# kind: "rel" (a is c of b) | "at" (a is in b) | "not" (a is not in b) | "either" (a in b or c)
Fact = namedtuple("Fact", "kind a b c start")


def _alt(words) -> str:
    return "|".join(re.escape(w) for w in sorted(set(words), key=len, reverse=True))


def _names(task):
    return QA10_NAMES if task == "qa10" else D.NAMES


def _locs(task):
    return QA10_LOCS if task == "qa10" else D.LOCATIONS


def _check(task):
    if task not in MIX_TASKS:
        raise ValueError(f"{task} is not generated here (held out: {HELD_OUT}; qa1/qa2 are babi_story's)")


def _regex(task) -> re.Pattern:
    n, l = _alt(_names(task)), _alt(_locs(task))
    if task == "qa4":
        return re.compile(rf"\bThe (?P<a>{l}) is (?P<d>{_alt(DIRS)}) of the (?P<b>{l})\.")
    parts = [rf"(?P<mp>{n}) (?:{_alt(D.MOVE_VERBS)}) the (?P<ml>{l})\.",
             rf"(?P<ip>{n}) is in the (?P<il>{l})\."]
    if task == "qa9":
        parts.append(rf"(?P<np>{n}) is (?:not|no longer) in the (?P<nl>{l})\.")
    if task == "qa10":
        parts.append(rf"(?P<ep>{n}) is either in the (?P<e1>{l}) or the (?P<e2>{l})\.")
    return re.compile(rf"\b(?:{'|'.join(parts)})")


def parse(task: str, text: str) -> list:
    """Every fact sentence of `task` in `text`, in text order."""
    _check(task)
    out = []
    for m in _regex(task).finditer(text):
        g = m.groupdict()
        if task == "qa4":
            out.append(Fact("rel", g["a"], g["b"], g["d"], m.start()))
        elif g.get("mp"):
            out.append(Fact("at", g["mp"], g["ml"], None, m.start()))
        elif g.get("ip"):
            out.append(Fact("at", g["ip"], g["il"], None, m.start()))
        elif g.get("np"):
            out.append(Fact("not", g["np"], g["nl"], None, m.start()))
        else:
            out.append(Fact("either", g["ep"], g["e1"], g["e2"], m.start()))
    return out


def question(task: str, key: tuple) -> str:
    if task == "qa4":
        form, x, y = key
        return f"What is {x} of the {y}?" if form == "of" else f"What is the {x} {y} of?"
    return f"Is {key[0]} in the {key[1]}?"


def parse_question(task: str, q: str) -> tuple:
    _check(task)
    q = q.strip()
    l = _alt(_locs(task))
    if task == "qa4":
        m = re.fullmatch(rf"What is ({_alt(DIRS)}) of the ({l})\?", q)
        if m:
            return ("of", m.group(1), m.group(2))
        m = re.fullmatch(rf"What is the ({l}) ({_alt(DIRS)}) of\?", q)
        if m:
            return ("subj", m.group(1), m.group(2))
    else:
        m = re.fullmatch(rf"Is ({_alt(_names(task))}) in the ({l})\?", q)
        if m:
            return (m.group(1), m.group(2))
    raise D.Ambiguous("question_unparsed", q)


def answer(task: str, facts: list, key: tuple):
    """Replay -> (answer or None, support indices).  qa4: the one stated fact
    the question names (bAbI asks only direct facts).  qa6 / qa9 / qa10: the
    person's last statement; a negation about another place is unknown (None)."""
    if task == "qa4":
        form, x, y = key
        hits = [i for i, f in enumerate(facts)
                if (form == "of" and f.c == x and f.b == y) or (form == "subj" and f.a == x and f.c == y)]
        if len(hits) != 1:
            return None, []
        f = facts[hits[0]]
        return (f.a if form == "of" else f.b), hits
    p, l = key
    last = max((i for i, f in enumerate(facts) if f.a == p), default=None)
    if last is None:
        return None, []
    f = facts[last]
    if f.kind == "at":
        a = "yes" if f.b == l else "no"
    elif f.kind == "not":
        a = "no" if f.b == l else None
    else:
        a = "maybe" if l in (f.b, f.c) else "no"
    return (a, [last]) if a else (None, [])


def _sentences(rng: random.Random, task: str, n: int):
    if task == "qa4":
        # a tree on a grid: every statement is between adjacent cells, so no
        # two facts can answer one question differently
        n = max(2, min(n, len(D.LOCATIONS) - 1))
        locs = rng.sample(D.LOCATIONS, n + 1)
        pos, taken, out = {locs[0]: (0, 0)}, {(0, 0)}, []
        for i in range(1, n + 1):
            prev = locs[rng.randrange(i)]
            free = [d for d in DIRS if (pos[prev][0] + _STEP[d][0], pos[prev][1] + _STEP[d][1]) not in taken]
            if not free:
                return None
            d = rng.choice(free)
            pos[locs[i]] = (pos[prev][0] + _STEP[d][0], pos[prev][1] + _STEP[d][1])
            taken.add(pos[locs[i]])
            out.append(f"The {locs[i]} is {d} of the {prev}." if rng.random() < 0.5
                       else f"The {prev} is {_OPP[d]} of the {locs[i]}.")
        rng.shuffle(out)
        return out
    names, locs = _names(task), _locs(task)
    people = rng.sample(list(names), rng.randint(2, len(names)))
    at, out = {}, []
    for _ in range(n):
        p, r = rng.choice(people), rng.random()
        if task == "qa9" and p in at and r < 0.25:
            out.append(f"{p} is no longer in the {at.pop(p)}.")
        elif task == "qa9" and r < 0.4:
            out.append(f"{p} is not in the {rng.choice(locs)}.")
            at.pop(p, None)
        elif task == "qa10" and r < 0.35:
            a, b = rng.sample(list(locs), 2)
            out.append(f"{p} is either in the {a} or the {b}.")
            at.pop(p, None)
        elif task != "qa6" and r < 0.55:
            at[p] = rng.choice(locs)
            out.append(f"{p} is in the {at[p]}.")
        else:
            at[p] = rng.choice(locs)
            out.append(f"{p} {rng.choice(D.MOVE_VERBS)} the {at[p]}.")
    return out


def story(rng: random.Random, task: str, n_facts: int):
    """-> (sentences, question, answer, support index), babi_story's contract.
    The answer is drawn uniformly over the answers the story allows, then the
    question, so yes/no/maybe stay balanced."""
    _check(task)
    for _ in range(100):
        sents = _sentences(rng, task, n_facts)
        if not sents:
            continue
        facts = parse(task, " ".join(sents))
        if len(facts) != len(sents):
            raise AssertionError(f"parsed {len(facts)} of {len(sents)}: {sents}")
        if task == "qa4":
            keys = [k for f in facts for k in (("of", f.c, f.b), ("subj", f.a, f.c))]
        else:
            keys = [(p, l) for p in sorted({f.a for f in facts}) for l in _locs(task)]
        ok = [(k, *answer(task, facts, k)) for k in keys]
        ok = [o for o in ok if o[1] is not None]
        if not ok:
            continue
        want = rng.choice(sorted({o[1] for o in ok}))
        k, a, sup = rng.choice([o for o in ok if o[1] == want])
        q = question(task, k)
        assert parse_question(task, q) == k
        return sents, q, a, max(sup)
    raise RuntimeError(f"no answerable {task} story in 100 draws at {n_facts} facts")
