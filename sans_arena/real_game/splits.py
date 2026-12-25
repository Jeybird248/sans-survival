"""Real-engine evaluation splits: which (attack, seed) fights are used to choose runs and which are kept back.

The seed only changes a fight in attacks whose script draws RND. The other 10 attacks give the same fight on
every seed (checked by compiling each attack with the bridge's seeded generator; see tests/test_real_splits.py),
so the old 69-fight set (23 attacks x seeds 0, 1, 2) counted each of those 10 fights three times.

  validation   used to compare runs and choose checkpoints, as often as needed.
               "val69": the old set (kept so new scores compare with bt-c2 / bt-d).
               "val49": the same fights with no repeats (10 fixed fights once + 13 random attacks x seeds 0-2).
  locked       random attacks only, seeds LOCKED_SEEDS (13 x 16 = 208 fights). Not used to choose anything.
               Run it once per final candidate; every run is appended to LOCKED_LOG so its use is on record.
               The 10 fixed fights cannot be held out (each has only one version, already in validation).

Training never sees these exact fights: training banks draw RND from random.Random with seeds
(1001 + round) * 1_000_003 + i, not from the bridge's generator, and the sim eval bank uses seeds 0-3.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

FIXED_ATTACKS = ("sans_bluebone", "sans_bonegap1", "sans_bonegap1fast", "sans_boneslideh", "sans_boneslidev",
                 "sans_intro", "sans_platforms1", "sans_platforms2", "sans_platforms4", "sans_platforms4hard")
RANDOM_ATTACKS = ("sans_bonegap2", "sans_bonestab1", "sans_bonestab2", "sans_bonestab3", "sans_final",
                  "sans_multi1", "sans_multi2", "sans_multi3", "sans_platformblaster", "sans_platformblasterfast",
                  "sans_platforms3", "sans_randomblaster1", "sans_randomblaster2")
VALIDATION_SEEDS = (0, 1, 2)
LOCKED_SEEDS = tuple(range(9000, 9016))
LOCKED_LOG = Path(__file__).resolve().parents[2] / "results" / "locked_test_log.jsonl"

assert not set(VALIDATION_SEEDS) & set(LOCKED_SEEDS)
assert not set(FIXED_ATTACKS) & set(RANDOM_ATTACKS)


def jobs(split):
    """(attack, seed) list for a split name: val69, val49 or locked."""
    if split == "val69":
        return [(a, s) for s in VALIDATION_SEEDS for a in sorted(FIXED_ATTACKS + RANDOM_ATTACKS)]
    if split == "val49":
        return [(a, 0) for a in FIXED_ATTACKS] + [(a, s) for s in VALIDATION_SEEDS for a in RANDOM_ATTACKS]
    if split == "locked":
        return [(a, s) for s in LOCKED_SEEDS for a in RANDOM_ATTACKS]
    raise ValueError(f"unknown split {split!r} (val69, val49, locked)")


def locked_uses(ckpt=None):
    """Earlier locked runs (all, or for one checkpoint path)."""
    if not LOCKED_LOG.exists():
        return []
    rows = [json.loads(line) for line in LOCKED_LOG.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if ckpt is None or r["ckpt"] == ckpt]


def log_locked(ckpt, reason, summary):
    LOCKED_LOG.parent.mkdir(parents=True, exist_ok=True)
    row = dict(time_utc=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), ckpt=ckpt, reason=reason,
               **{k: summary[k] for k in ("survival_rate", "mean_hits", "mean_hp_lost", "no_hit_rate", "runs")
                  if k in summary})
    with LOCKED_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
