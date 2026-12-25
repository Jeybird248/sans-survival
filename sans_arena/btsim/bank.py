"""Episode banks for BTArena: the real game's attacks, shuffled and varied.

Training episodes chain 1-3 attacks drawn from the pool in random order; each attack is independently
mirrored left-right (p=0.5) and time-scaled (speed x U[0.9, 1.1], p=0.5; otherwise exact speed). Script
RND draws differ per episode. The exact, unmodified attacks are the evaluation set; the real fight's
fixed order (script.FIGHT_ORDER) is held out for the final test.
"""
import math
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .script import compile_episode, SCRIPTS, MENU_BOX, LAYOUT_BOX

TRAIN_POOL = [s for s in SCRIPTS if s not in ("sans_final", "sans_spare")]
H_MAX, E_MAX, T_MAX = 448, 128, 3600   # sans_final: 437 rows, 3182 ticks (more when slowed)


def _final_episode(seed, rng, span, mirror_p, speed_p, speed_lo, speed_hi):
    """A piece of sans_final (the long last attack) for the reverse curriculum: the episode starts `span` ticks
    (+-60) before the attack ends and runs to its end, so the agent first learns the ending and the start point
    then moves back. The simulator starts mid-attack by replaying the heart events up to the start tick."""
    mirror = rng.random() < mirror_p
    speed = rng.uniform(speed_lo, speed_hi) if rng.random() < speed_p else 1.0
    s = compile_episode(["sans_final"], seed=seed, speed=[speed], mirror=[mirror], start_box=LAYOUT_BOX)
    haz, ev, box, ln = s.arrays(H_MAX, E_MAX, T_MAX)
    start = int(min(max(0, ln - span + rng.randint(-60, 60)), max(0, ln - 120)))
    return haz, ev, box, ln, f"final@{start}", start


def _episode(args):
    seed, pool, k_max, mirror_p, speed_p, speed_lo, speed_hi, final_p, final_span = args
    rng = random.Random(seed)
    if final_p > 0 and rng.random() < final_p:
        return _final_episode(seed, rng, final_span, mirror_p, speed_p, speed_lo, speed_hi)
    for _ in range(10):
        k = rng.randint(1, k_max)
        names = [rng.choice(pool) for _ in range(k)]
        mirror = [rng.random() < mirror_p for _ in names]
        speed = [rng.uniform(speed_lo, speed_hi) if rng.random() < speed_p else 1.0 for _ in names]
        start = rng.choice([MENU_BOX, LAYOUT_BOX])  # real fight: menu box; single-attack mode: layout box
        s = compile_episode(names, seed=seed, speed=speed, mirror=mirror, start_box=start)
        if len(s.rows) <= H_MAX and len(s.events) <= E_MAX and len(s.box) <= T_MAX:
            haz, ev, box, ln = s.arrays(H_MAX, E_MAX, T_MAX)
            return haz, ev, box, ln, "+".join(n.replace("sans_", "") for n in names), 0
        k_max = max(1, k - 1)
    raise RuntimeError("could not fit an episode")


def _chunk(args):
    seeds, rest = args
    return [_episode((s,) + rest) for s in seeds]


def make_bank(n, seed, pool=None, attacks=TRAIN_POOL, k_max=3, mirror_p=0.5, speed_p=0.5,
              speed_lo=0.9, speed_hi=1.1, workers=None, final_p=0.0, final_span=600):
    rest = (tuple(attacks), k_max, mirror_p, speed_p, speed_lo, speed_hi, final_p, final_span)
    seeds = [seed * 1_000_003 + i for i in range(n)]
    if pool is not None:
        per = max(1, math.ceil(n / 32))
        chunks = [(seeds[i:i + per], rest) for i in range(0, n, per)]
        eps = [e for part in pool.map(_chunk, chunks) for e in part]
    else:
        eps = _chunk((seeds, rest))
    return stack(eps)


def stack(eps):
    haz = np.stack([e[0] for e in eps])
    ev = np.stack([e[1] for e in eps])
    tmax = max(e[3] for e in eps) + 2
    box = np.stack([e[2][:tmax] for e in eps])
    lens = np.array([e[3] for e in eps], np.int64)
    names = [e[4] for e in eps]
    starts = np.array([e[5] if len(e) > 5 else 0 for e in eps], np.int64)
    return (haz, ev, box, lens, starts), names


def eval_bank(seeds_per_attack=4, attacks=TRAIN_POOL, final=False):
    """Every attack exactly as in the game (no mirror, normal speed), a few RND seeds each (+ the whole
    sans_final when final=True)."""
    eps = []
    for a in list(attacks) + (["sans_final"] if final and "sans_final" not in attacks else []):
        for s in range(seeds_per_attack):
            sch = compile_episode([a], seed=900_000 + s, start_box=LAYOUT_BOX)  # as real single-attack play
            haz, ev, box, ln = sch.arrays(H_MAX, E_MAX, T_MAX)
            eps.append((haz, ev, box, ln, a.replace("sans_", "")))
    return stack(eps)
