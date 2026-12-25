"""Record a policy playing the real Bad Time Simulator (pinned C2 export) to an MP4.

The engine farm steps the game without drawing; here the runtime's own 2D draw is called after every
decision (2 engine frames), and the canvas is saved, so the video shows exactly what the engine did.
One video frame per decision = 30 fps = real time. A caption line shows the attack, hits and HP.

  python scripts/record_real_demo.py --ckpt checkpoints/bt-e_stage1.pt \
      --fights sans_bonestab1:9000 sans_final:9000 --out runs/demo.mp4
"""
import argparse
import base64
import io
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sans_arena.real_game.farm import EngineFarm  # noqa: E402
from sans_arena.agent import load_agent  # noqa: E402

# draw with the runtime's own renderer (WebGL when present, so blue/orange tints show), then grab the canvas
GRAB = "()=>{const r=cr_getC2Runtime(); r.k ? r.Kb() : r.ed(); return r.canvas.toDataURL('image/png');}"
REAL_HP = 92


def frame(farm, caption):
    url = farm.run(farm.pages[0].evaluate(GRAB))
    img = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    out = Image.new("RGB", (img.width, img.height + 28), (0, 0, 0))
    out.paste(img, (0, 28))
    ImageDraw.Draw(out).text((8, 8), caption, fill=(255, 255, 255))
    return np.asarray(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fights", nargs="+", required=True, help="attack:seed")
    p.add_argument("--out", required=True)
    p.add_argument("--label", default="")
    p.add_argument("--max-steps", type=int, default=2000)
    a = p.parse_args()
    agent, k = load_agent(a.ckpt)
    farm = EngineFarm(1, k_near=k, video=True).start()   # WebGL and the real 92 HP
    writer = imageio.get_writer(a.out, fps=30, codec="libx264", quality=7, macro_block_size=4)
    summary = []
    try:
        for spec in a.fights:
            atk, seed = spec.rsplit(":", 1)
            obs = farm.reset([(atk, int(seed))])
            hits, died, lost, dead_steps = 0, None, 0.0, 0
            name = atk.replace("sans_", "")
            for step in range(a.max_steps):
                state = "hit at 0 HP: dead" if died is not None else ""
                writer.append_data(frame(farm, f"{a.label}  {name} (seed {seed})  hits {hits}  {state}"))
                act = agent.act(obs, greedy=True)
                obs, h, ended = farm.step(act)
                hits += int(h[0])
                died, lost = farm.hp[0]
                if bool(ended[0]):
                    break
                if died is not None:      # show the death (game over) for 3 s, then stop
                    dead_steps += 1
                    if dead_steps > 90:
                        break
            for _ in range(30):   # hold the last frame 1 s
                writer.append_data(frame(farm, f"{a.label}  {name} (seed {seed})  done: {hits} hits, "
                                               f"{'survived' if died is None else 'would die at 92 HP'}"))
            summary.append(dict(attack=atk, seed=int(seed), hits=hits, survived=died is None))
            print(summary[-1], flush=True)
    finally:
        writer.close()
        farm.close()


if __name__ == "__main__":
    main()
