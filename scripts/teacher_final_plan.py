"""Plan the look-ahead teacher for one real-game seed of sans_final in the simulator (feasibility test).

  python scripts/teacher_final_plan.py SEED BEAM out.json
Then replay in the real engine (92 HP, script RND synced): python scripts/teacher_final_replay.py out.json SEED
"""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sans_arena.btsim.bank import stack, H_MAX, E_MAX, T_MAX, LAYOUT_BOX
from sans_arena.btsim.script import compile_episode
from sans_arena.btsim.sim import BTArena
from sans_arena.btsim.teacher import plan
torch.set_num_threads(8)
seed, beam = int(sys.argv[1]), int(sys.argv[2])
s = compile_episode(["sans_final"], seed=seed, game_rng=True, start_box=LAYOUT_BOX)
haz, ev, box, ln = s.arrays(H_MAX, E_MAX, T_MAX)
(haz, ev, box, lens, starts), _ = stack([(haz, ev, box, ln, "final", 0)])
env = BTArena(1, "cpu", max_hits=10**9); env.set_bank(haz, ev, box, lens, starts); env.reset_fixed(torch.arange(1))
acts, hits = plan(env, beam=beam)
a = [int(x) for x in acts[0].tolist() if x >= 0]
print("teacher sim hits", float(hits[0]), "decisions", len(a))
json.dump(a, open(sys.argv[3], "w"))
