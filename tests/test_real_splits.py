"""The real-engine split lists match what the attack scripts do, and the locked set stays separate."""
import hashlib
import os

import pytest

from sans_arena.btsim.script import SCRIPT_DIR, compile_episode
from sans_arena.real_game import splits
from sans_arena.real_game.session import ATTACKS

pytestmark = pytest.mark.skipif(not os.path.isdir(SCRIPT_DIR), reason="third_party attack scripts not present")


def _fight(attack, seed):
    s = compile_episode([attack], seed=seed, game_rng=True)
    return hashlib.md5(repr((s.rows, s.events, s.box)).encode()).hexdigest()


def test_lists_cover_every_attack():
    assert sorted(splits.FIXED_ATTACKS + splits.RANDOM_ATTACKS) == sorted(a for a in ATTACKS if a != "sans_spare")


@pytest.mark.parametrize("attack", splits.FIXED_ATTACKS)
def test_fixed_attacks_ignore_seed(attack):
    assert len({_fight(attack, s) for s in (0, 1, 2, splits.LOCKED_SEEDS[0])}) == 1


@pytest.mark.parametrize("attack", splits.RANDOM_ATTACKS)
def test_random_attacks_differ_by_seed(attack):
    seeds = splits.VALIDATION_SEEDS + splits.LOCKED_SEEDS
    assert len({_fight(attack, s) for s in seeds}) == len(seeds)


def test_split_sizes_and_no_overlap():
    v69, v49, lk = (splits.jobs(n) for n in ("val69", "val49", "locked"))
    assert (len(v69), len(v49), len(lk)) == (69, 49, 208)
    assert {_fight(*j) for j in v49} == {_fight(*j) for j in v69}       # val49 = val69 without repeats
    assert not {_fight(*j) for j in lk} & {_fight(*j) for j in v69}       # no locked fight is in validation
