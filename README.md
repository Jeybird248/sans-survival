# Sans Survival AI

A small neural network that plays [Bad Time Simulator](https://github.com/Jcw87/c2-sans-fight), a fan-made version of the Sans fight from Undertale. The network controls only the heart. It learned in a fast copy of the fight and was then tested in the real game.

This repository holds the final network, the simulator, the training code, and the code that runs the network in the real game. The blog post is at <https://jeybird248.github.io/games/sans-survival/>.

## Results

Each fight is one attack in the real game with 92 HP. The test seeds were not used to choose the network.

| Fights | Survived | No hits | Mean hits |
|---|---:|---:|---:|
| 12 random attacks, 16 seeds each | 192 of 192 | 73% | 0.5 |
| Final attack (`sans_final`), 16 seeds | 0 of 16 | 0% | 138 |

The network does not survive the final attack. A search that can see the future does survive it on seed 9000, with 1 HP left. Its moves are in `results/teacher_final_9000_moves.json`.

That replay changes one setting (`sync_rnd`): the attack script gets its own random-number stream. In the normal game, screen shake draws from the same stream, so earlier moves change the direction of later slams. The scores in the table use the normal game.

The network does not read pixels. It acts 30 times per second. Before each action, it receives the position, size, angle, color, and velocity of the 24 nearest objects. It also receives the state of the heart and the box.

## Set up

Use Python 3.11.

```bash
pip install -r requirements.txt
playwright install chromium
bash scripts/get_game.sh
```

`get_game.sh` downloads the game into `third_party/` at two fixed revisions and checks the files. The simulator reads the attack scripts from this download, so it needs this step too. The game is not part of this repository.

## Run

Run all commands from the repository root.

```bash
# Test the network on 69 real-game fights
python -m sans_arena.real_game.farm --ckpt checkpoints/bt-e_stage1.pt --split val69 --out runs/val69.json

# Record a video of two fights
mkdir -p runs
python scripts/record_real_demo.py --ckpt checkpoints/bt-e_stage1.pt \
    --fights sans_bonestab1:9000 sans_final:9000 --out runs/demo.mp4

# Replay the search result that survives the final attack
python scripts/teacher_final_replay.py results/teacher_final_9000_moves.json 9000

# Train a new network in the simulator (use a GPU)
python -m sans_arena.btsim.train --run-dir runs/train --num-envs 4096 --max-minutes 35

# Run the tests
python -m pytest -q
```

The final network came from several training runs in sequence. One training command does not reproduce it.

## Files

| Path | Contents |
|---|---|
| `checkpoints/bt-e_stage1.pt` | Final network: 1.37 million parameters, 5.5 MB |
| `sans_arena/agent.py` | Network definition and checkpoint loader |
| `sans_arena/btsim/` | Simulator, training, and the search that sees the future |
| `sans_arena/real_game/` | Code that runs the real game in a headless browser |
| `scripts/` | Game download, video recording, and final-attack replay |
| `results/` | Recorded real-game scores for the final network |
| `docs/real_game_spec.md` | Game mechanics that the simulator copies |

This project is not affiliated with Undertale or Bad Time Simulator.
