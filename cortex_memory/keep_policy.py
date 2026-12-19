"""The learned keep policy (v2_keep_policy, 2026-12-19).

Henry: no heuristics or rules in the model; a very useful old fact must be able
to outlive new rows that matter less ("a memory system, not a recent summary").
So E's keep/evict choice is one learned ranking of all K stored + W new rows:

  * no age penalty (the `- beta * age` of gated_v2) and no age input.  The one
    time-like thing the net sees is whether a row is being written NOW, which it
    needs to replace an outdated fact when its update arrives;
  * no slot-class quota: any row can keep any seat, so the few slots that hold
    facts are not capped at K/W chunks;
  * it STARTS from what worked: a row's novelty, how far its slot moved from the
    previous chunk's write (the v2_keep_novel rule: Q7, Q9).  Novelty is an input
    recorded when the row is written, its weight is trained, and the net adds to
    it, so training can sharpen, bend or drop it.  The old E score head is not
    used: trained as a correction to age, alone it holds the two content slots at
    chance (96 stories, fb@48558);
  * rows are scored TOGETHER (attention over the candidate set), so "already in
    memory" or "replaced by this new row" are things it can learn.

Two ways to train the same policy:
  option 1  contested() below: backprop through the hard choice;
  option 2  retained_value_loss(): each row's MEASURED effect on later loss
            (evals/measure_row_value.py -> tools/fit_keep_policy.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


SCALE = 10.0        # novelty's sd is ~0.1: puts the closest calls on the sigmoid's slope


def novelty(new: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    """1 - cos to the previous chunk's same slot, [..., W] (read_probe.novelty_scores)."""
    return 1.0 - (F.normalize(new.float(), dim=-1) * F.normalize(prev.float(), dim=-1)).sum(-1)


def row_novelty(rows: torch.Tensor, W: int) -> torch.Tensor:
    """Every recorded row's novelty, rows [B, chunks * W, D] -> [B, chunks * W].
    Chunk 0 has no past and takes chunk 1's, as the rule does."""
    later = novelty(rows[:, W:], rows[:, :-W])
    return torch.cat([later[:, :W], later], dim=1)


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.up, self.down = nn.Linear(dim, 2 * dim), nn.Linear(2 * dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)         # no mask, no positions: a set
        x = x + self.out(a.transpose(1, 2).reshape(B, N, C))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class KeepNet(nn.Module):
    """[B, N, D] unit-rms rows, the last `n_new` just written, and their novelty
    [B, N] -> [B, N] scores.  The head starts at zero, so a fresh net ranks by
    SCALE * (start[0] * novelty + start[1] * just written).  At 0.2 about 87% of a
    new chunk's rows get in and then have to hold their seat on novelty alone."""

    def __init__(self, hidden: int, dim: int = 256, heads: int = 4, layers: int = 2):
        super().__init__()
        self.start = nn.Parameter(torch.empty(2))
        self.inp = nn.Linear(hidden + 2, dim)
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, 1)
        self.reset_start()

    def reset_start(self) -> None:
        with torch.no_grad():
            self.start.copy_(torch.tensor([1.0, 0.2]))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, rows: torch.Tensor, n_new: int, nov: torch.Tensor) -> torch.Tensor:
        is_new = torch.zeros_like(nov)
        is_new[:, -n_new:] = 1.0
        given = torch.stack([nov, is_new], -1).to(self.inp.weight.dtype)
        x = self.inp(torch.cat([rows.to(given.dtype), given], -1))
        for b in self.blocks:
            x = b(x)
        return SCALE * (given @ self.start) + self.head(self.norm(x)).squeeze(-1)


def split_top(scores: torch.Tensor, K: int):
    """Keep the K best-scored candidates -> (keep [B, K] in candidate order,
    kept worst-first [B, N-K], dropped best-first [B, N-K]).  Candidates are in
    write order, so the kept rows stay in write order."""
    order = scores.argsort(dim=1, descending=True, stable=True)
    n_out = scores.shape[1] - K
    return order[:, :K].sort(dim=1).values, order[:, K - n_out:K].flip(1), order[:, K:]


def contested(cand: torch.Tensor, scores: torch.Tensor, K: int):
    """Option 1: the hard keep in the forward, straight-through in the backward.

    The n_out closest calls are the worst kept rows against the best dropped
    ones.  For each, g = sigmoid(s_kept - s_dropped) gets the first-order loss
    change between this buffer and the one that swaps the two, rows in write
    order: gated_v2's (replaced - kept) line, the estimator that measured 62%
    right (the one-slot version was chance, eviction_estimator_probe.py).
    -> (rows [B, K, D], keep, dropped)."""
    keep, weak, drop = split_top(scores, K)
    B, N, D = cand.shape
    hard = cand.gather(1, keep.unsqueeze(-1).expand(-1, -1, D))
    if not (torch.is_grad_enabled() and scores.requires_grad):
        return hard, keep, drop
    n_out = N - K
    mask = torch.zeros(B, N, dtype=torch.bool, device=cand.device).scatter_(1, keep, True)
    alt = mask.unsqueeze(1).repeat(1, n_out, 1)              # [B, n_out, N]: one swap each
    alt.scatter_(2, weak.unsqueeze(-1), False).scatter_(2, drop.unsqueeze(-1), True)
    pos = torch.arange(N, device=cand.device)
    idx = ((~alt).long() * N + pos).argsort(dim=2)[..., :K]  # the swapped sets, write order
    with torch.no_grad():
        swapped = cand.gather(1, idx.reshape(B, -1, 1).expand(-1, -1, D)).view(B, n_out, K, D)
        line = hard.unsqueeze(1) - swapped
    g = torch.sigmoid(scores.gather(1, weak) - scores.gather(1, drop))
    st = (g - g.detach()).view(B, n_out, 1, 1).to(cand.dtype)     # 0 in the forward
    return hard + (st * line).sum(1), keep, drop


def retained_value_loss(scores: torch.Tensor, value: torch.Tensor, K: int) -> torch.Tensor:
    """Option 2: minus the measured value the top-K set holds, softened at the
    cut.  LINEAR in `value`, so measurement noise averages out over chains
    instead of being fitted (a ranking loss would learn the noise's order).
    The cut is the midpoint of the K-th and K+1-th scores and is not detached:
    a seat has an opportunity cost."""
    top = scores.topk(K + 1, dim=1).values
    cut = top[:, K - 1:].mean(1, keepdim=True)
    return -(value * torch.sigmoid(scores - cut)).sum(1).mean()
