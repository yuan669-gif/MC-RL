import sys
from pathlib import Path
import numpy as np
from PIL import Image

RUN = Path(__file__).resolve().parent.parent
H = RUN.parents[2]
sys.path.insert(0, str(H))
sys.path.insert(0, str(RUN / 'src'))
from collect_flock import arena
from collect_new_data import water_blocks, difference_mask, pose_for

seed = 9860
env = arena(seed, extra_blocks=(water_blocks(),), resolution=128)

def step(cmd=''):
    a = env.action_space.no_op()
    if cmd:
        a['scene_cmd'][:len(cmd)] = np.frombuffer(cmd.encode('ascii'), np.uint8)
    obs, _, done, _ = env.step(a)
    if done:
        raise RuntimeError('done')
    return obs['pov'].copy()

def settle(n):
    for _ in range(n):
        step()

def run_case(name, x, y, z, px=.5, pz=.5):
    h = 1.4
    yaw, pitch = pose_for(px, pz, x, z, y, h)
    step(f'/tp @p {px} 64 {pz} {yaw:.3f} {pitch:.3f}')
    settle(4)
    before = [step() for _ in range(3)]
    step(f'/summon minecraft:cow {x:.3f} {y:.3f} {z:.3f} {{NoAI:1b,NoGravity:1b,Silent:1b,Tags:["dbg"]}}')
    settle(2)
    image = [step() for _ in range(3)]
    step('/tp @e[tag=dbg] 0 -100 0')
    settle(4)
    after = [step() for _ in range(3)]
    for i in range(3):
        Image.fromarray(before[i]).save(RUN / 'qa' / f'{name}_{i}_before.png')
        Image.fromarray(image[i]).save(RUN / 'qa' / f'{name}_{i}_image.png')
        Image.fromarray(after[i]).save(RUN / 'qa' / f'{name}_{i}_after.png')
        a, b, c = [x.astype(np.int16) for x in (before[i], image[i], after[i])]
        noise = np.max(np.abs(b - c), axis=2)
        change = np.minimum(np.max(np.abs(a - b), axis=2), np.max(np.abs(b - c), axis=2))
        raw = ((change >= 18) & (noise <= 10))
        m, info = difference_mask(before[i], image[i], after[i])
        print(name, i, 'yaw', yaw, 'pitch', pitch, 'diff', int((np.abs(a-b).max(2)>10).sum()),
              'noise', int((noise>10).sum()), 'raw', int(raw.sum()), 'mask', None if m is None else int(m.sum()), info, flush=True)

try:
    env.reset(); step('/gamerule doMobSpawning false'); step('/gamerule randomTickSpeed 0'); settle(20)
    run_case('land', 2.0, 64.0, 1.5)
    run_case('water', 0.0, 63.0, 8.0, px=.5, pz=1.2)
finally:
    env.close()
