"""Segment-local write slots (2026-12-11, Henry's design).

Today all W summary slots attend the whole chunk, so nothing makes a chunk's
rows split its content.  Here the first W - n_global slots are LOCAL: they are
divided evenly into n_seg segments, and a local slot sees only its segment's
tokens (+- margin, so a fact on a boundary is not cut), the carried rows, and
the earlier slots of its own segment.  The last n_global slots see everything
(cross-segment facts, a gist), and they come last so they also see the local
slots.  Real tokens and carried rows keep plain causal attention, so the text
model is untouched.

One function owns the slot -> segment map so the graft (the mask) and the
probes (which rows hold which quarter) cannot drift apart.
"""
from __future__ import annotations

from typing import List, Optional

import torch


def slot_segments(W: int, n_seg: int, n_global: int) -> List[Optional[int]]:
    """Segment of each write slot, None = sees the whole chunk."""
    n_local = W - n_global
    if n_seg < 2 or n_global < 0 or n_local < n_seg or n_local % n_seg:
        raise ValueError(
            f"write_segments={n_seg}, write_global={n_global} do not split "
            f"{W} write slots: need >= 2 segments and (W - global) a positive "
            f"multiple of the segment count")
    per = n_local // n_seg
    return [j // per for j in range(n_local)] + [None] * n_global


def segment_bounds(L: int, n_seg: int, margin: int) -> list:
    """Token window [lo, hi) of each segment of an L-token chunk, +- margin."""
    b = [round(k * L / n_seg) for k in range(n_seg + 1)]
    return [(max(0, b[k] - margin), min(L, b[k + 1] + margin)) for k in range(n_seg)]


def token_segment(pos: float, L: int, n_seg: int) -> int:
    """Segment holding token position pos of an L-token chunk (margin ignored)."""
    return min(n_seg - 1, max(0, int(n_seg * pos / max(L, 1))))


def write_mask(n_carry: int, L: int, segs: list, margin: int,
               device=None) -> torch.Tensor:
    """[S, S] bool attention mask, True = may attend, for the packed layout
    [carry (n_carry) | tokens (L) | summary (len(segs))].  Causal everywhere
    except the local summary rows.  Every row keeps at least itself."""
    n_sum = len(segs)
    S = n_carry + L + n_sum
    m = torch.ones(S, S, dtype=torch.bool, device=device).tril()
    local = [s for s in segs if s is not None]
    if not local:
        return m
    bounds = segment_bounds(L, max(local) + 1, margin)
    r0 = n_carry + L
    for j, s in enumerate(segs):
        if s is None:
            continue
        row = m[r0 + j]
        row[n_carry:] = False
        lo, hi = bounds[s]
        row[n_carry + lo:n_carry + hi] = True
        for i in range(j + 1):
            if segs[i] == s:
                row[r0 + i] = True
    return m
