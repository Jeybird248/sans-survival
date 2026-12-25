"""Look-ahead teacher: beam search through the (deterministic) simulator to find a hit-free path.

The teacher is allowed to see the future (it plays the simulator, trying every move); the student is
not. The student is trained to copy the teacher's moves from what is on screen only (see distill.py).

plan(env, starts, beam) : from a batch of simulator states, search to the end of each episode and return
the best move sequence for each (plus its hits). States are any BTArena batch; search cost is
beam * 9 simulator steps per decision.
"""
from __future__ import annotations

import torch

from .script import COLOR, KIND, K_PLAT, T0, T1, AIM, NEVER
from .sim import BTArena, N_ACTIONS, HIT_HALF, WHITE, BLUE, ORANGE

_SKIP = {"dirs", "gdir", "bank", "_geo"}


def state_tensors(env):
    return {k: v for k, v in vars(env).items() if torch.is_tensor(v) and k not in _SKIP and v.dim() >= 1
            and v.shape[0] == env.n}


def take(env, idx, out=None):
    """A new BTArena whose env j is a copy of env idx[j] of `env`."""
    o = out or BTArena.__new__(BTArena)
    for k, v in vars(env).items():
        if k not in state_tensors(env):
            setattr(o, k, v)
    for k, v in state_tensors(env).items():
        setattr(o, k, v[idx].clone())
    o.n = int(idx.numel())
    o.act_noise = 0.0
    return o


def clearance(env):
    """Distance (px) from the heart's 4x4 hitbox to the nearest hazard that could hurt it now."""
    geo = env._geo
    color = env.haz[..., COLOR]
    moving = (env.vel != 0).any(1)
    harm = geo["active"] & ((color == WHITE) | ((color == BLUE) & moving[:, None]) | ((color == ORANGE) & ~moving[:, None]))
    # warnings / not-yet-active stabs and beams still count (they are about to hurt)
    soon = geo["visible"] & ~geo["active"] & (env.haz[..., KIND] != K_PLAT)
    c, s = torch.cos(geo["a"]), torch.sin(geo["a"])
    px, py = env.pos[:, 0:1] - geo["cx"], env.pos[:, 1:2] - geo["cy"]
    lx, ly = (c * px + s * py).abs() - geo["hw"] - HIT_HALF, (-s * px + c * py).abs() - geo["hh"] - HIT_HALF
    d = torch.sqrt(lx.clamp_min(0) ** 2 + ly.clamp_min(0) ** 2) + torch.maximum(lx, ly).clamp_max(0)
    big = torch.full_like(d, 1e3)
    d_harm = torch.where(harm, d, big).min(1).values
    d_soon = torch.where(soon, d, big).min(1).values
    return d_harm, d_soon


def compact(env):
    """Drop hazard rows no env in the batch can see again (padding, or gone for good), in place.
    Row order is kept; nothing else refers to row indices."""
    h = env.haz
    pad = h[..., T0] >= NEVER
    gone = (h[..., T1] <= env.tick[:, None]) & (h[..., AIM] == 0)
    keep = ~(pad | gone).all(0)
    if bool(keep.all()):
        return
    if not bool(keep.any()):
        keep[0] = True
    env.haz = h[:, keep].contiguous()


def raw_step(env, action):
    h0 = env.hits.clone()
    for i in range(2):
        env._tick(action, first=(i == 0))
    env.last_action = action
    return env.hits - h0


@torch.no_grad()
def plan(env, beam=128, margin=12.0, max_steps=None, cell=4.0, w_clear=1.0, w_move=0.01, policy=None, w_value=1.0):
    """Beam search from every state of `env` to its episode end. Returns (actions [n, T] long with -1 after
    the end, hits [n]). Score = -1000*hits + accumulated min(clearance, margin): avoid hits first, then
    prefer paths that keep room around the heart.
    policy (optional, a trained Agent): its critic's estimate of future hits ranks candidates (look-ahead
    beyond the beam), and the path the policy itself would play is always kept, so the teacher never does
    worse than the policy."""
    dev = env.device
    n = env.n
    root = torch.arange(n, device=dev)
    cur = take(env, root)
    compact(cur)
    owner = root.clone()                       # which start each beam member belongs to
    prot = torch.ones(n, dtype=torch.bool, device=dev)   # member following the policy's own greedy path
    score = torch.zeros(n, device=dev)
    hist = torch.zeros((n, 0), dtype=torch.long, device=dev)
    remaining = ((env.ep_len - env.tick) / 2).ceil().long()
    T = int(remaining.max()) if max_steps is None else min(int(remaining.max()), max_steps)
    for step in range(T):
        live_start = remaining > step          # starts whose episode is still running
        m = cur.n
        idx = torch.arange(m, device=dev).repeat_interleave(N_ACTIONS)
        acts = torch.arange(N_ACTIONS, device=dev).repeat(m)
        if policy is not None:
            pg = policy.act(cur.observe(), greedy=True)
            child_prot = prot[idx] & (acts == pg[idx])
        else:
            child_prot = torch.zeros_like(acts, dtype=torch.bool)
        nxt = take(cur, idx)
        gained = raw_step(nxt, acts)
        dh, ds = clearance(nxt)
        alive = live_start[owner[idx]]
        sc = score[idx] - 1000.0 * gained * alive + alive * w_clear * (torch.minimum(dh, torch.tensor(margin, device=dev))
                                                             + 0.25 * torch.minimum(ds, torch.tensor(margin, device=dev)))
        # tie-breaks so equally safe paths are labelled consistently: prefer standing still, then keeping the move
        sc = sc - alive * (w_move * (acts != 0).float() + w_move * (acts != cur.last_action[idx]).float())
        # finished starts just carry their single best path forward (action 0)
        sc = torch.where(alive | (acts == 0), sc, torch.full_like(sc, -1e12))
        own = owner[idx]
        rk = sc
        if policy is not None:
            v = policy.evaluate(nxt.observe())[3]       # about -(discounted hits still to come)
            rk = sc + alive * 1000.0 * w_value * v
        rk = rk + child_prot * 1e9
        # dedupe near-identical states (same start, same px position, same vertical speed bucket)
        key = (own * 1_000_003 + (nxt.pos[:, 0] / cell).round().long() * 1009 + (nxt.pos[:, 1] / cell).round().long()) * 64 \
            + (nxt.vel[:, 1] / 20).round().long().clamp(-31, 31) + 32
        order = torch.argsort(rk, descending=True)
        k_sorted = key[order]
        uk, inv = torch.unique(k_sorted, return_inverse=True)
        pos_in = torch.arange(order.numel(), device=dev)
        firstpos = torch.full((uk.numel(),), order.numel(), device=dev, dtype=torch.long).scatter_reduce(0, inv, pos_in, "amin")
        first = pos_in == firstpos[inv]
        cand = order[first]
        # keep top `beam` per start (or 1 if that start is finished)
        own_c = own[cand]
        rank = torch.zeros_like(own_c)
        # rank within owner: candidates are already score-sorted, so count earlier same-owner entries
        oc = own_c
        # vectorised rank: stable sort by owner keeps score order inside each owner
        s_idx = torch.sort(oc, stable=True).indices
        so = oc[s_idx]
        start_of = torch.searchsorted(so, so, right=False)
        r = torch.arange(so.numel(), device=dev) - start_of
        rank[s_idx] = r
        cap = torch.where(live_start[oc], beam, 1)
        keep = cand[rank < cap]
        cur = take(nxt, keep)
        if step % 8 == 0:
            compact(cur)
        owner = own[keep]
        score = sc[keep]
        prot = child_prot[keep]
        hist = torch.cat([hist[idx[keep]], acts[keep, None]], 1)
    # best member per start
    best = torch.full((n,), -1e18, device=dev).scatter_reduce(0, owner, score, "amax")
    is_best = score == best[owner]
    sel = torch.zeros(n, dtype=torch.long, device=dev)
    sel[owner[is_best]] = torch.nonzero(is_best).flatten()
    actions = hist[sel]
    hits = cur.hits[sel] - env.hits
    steps = torch.arange(actions.shape[1], device=dev)[None]
    actions = torch.where(steps < remaining[:, None], actions, torch.full_like(actions, -1))
    return actions, hits
