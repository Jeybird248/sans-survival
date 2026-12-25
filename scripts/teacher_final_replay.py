"""Replay planned moves for sans_final in the real engine with the real 92 HP and the script RND on its own stream
(so slam directions match the simulator). Prints the lowest HP and the HP after each hit.

  python scripts/teacher_final_replay.py out.json SEED
"""
import json, sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sans_arena.real_game.farm import EngineFarm
acts = json.load(open(sys.argv[1])); seed = int(sys.argv[2])
farm = EngineFarm(1, video=True); farm.sync_rnd = True; farm.start(); farm.reset([("sans_final", seed)])
low, log = 92, []
for k, a in enumerate(acts):
    _, h, ended = farm.step(torch.tensor([a]))
    o = farm._cur[0]; hp = 92 - o["hp_lost"]; kr = o["kr"]
    low = min(low, hp)
    if h[0] > 0 or k % 150 == 0: log.append((2 * (k + 1), round(hp), round(kr), int(h[0])))
    if bool(ended[0]): break
farm.close()
print("lowest HP", low); print("(tick, HP, KR, hit):", log)
