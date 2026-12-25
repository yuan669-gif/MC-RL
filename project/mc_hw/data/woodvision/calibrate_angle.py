import math
import numpy as np
from PIL import Image
from minerl.herobraine.hero.handlers.translation import TranslationHandler
from minerl.herobraine.hero import spaces
from mc_rl.privileged import encode_block
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper
from survive_day.constants import MAX_EPISODE_STEPS
from mc_rl.features import snapshot

LO = (-16, -4, -16)
HI = (16, 12, 16)
SH = tuple(hi - lo + 1 for lo, hi in zip(LO, HI))
N = SH[0] * SH[1] * SH[2]


class WideGrid(TranslationHandler):
    name = 'wood_grid'
    def __init__(self):
        super().__init__(spaces.Box(low=0, high=16, shape=(N,), dtype=np.int8))
    def to_string(self): return self.name
    def xml_template(self):
        return ('<ObservationFromGrid><Grid name="wood_grid">'
                f'<min x="{LO[0]}" y="{LO[1]}" z="{LO[2]}"/>'
                f'<max x="{HI[0]}" y="{HI[1]}" z="{HI[2]}"/>'
                '</Grid></ObservationFromGrid>')
    def from_hero(self, info):
        cells = info.get('wood_grid')
        out = np.zeros(N, dtype=np.int8)
        if cells:
            out[:min(len(cells), N)] = [encode_block(c) for c in cells[:N]]
        return out


class PSpec(SurviveDayEnvSpec):
    def create_observables(self):
        return super().create_observables() + [WideGrid()]


def extract_logs(obs):
    g = np.asarray(obs['wood_grid']).reshape(SH[::-1])  # (x,y,z) returned? reshape (x,y,z)
    # Malmo flattening is x fastest, then z, then y => shape (y,z,x)
    g = np.asarray(obs['wood_grid']).reshape((SH[1], SH[2], SH[0]))
    loc = obs['location_stats']
    px = float(np.asarray(loc['xpos']).reshape(-1)[0])
    py = float(np.asarray(loc['ypos']).reshape(-1)[0])
    pz = float(np.asarray(loc['zpos']).reshape(-1)[0])
    off = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz])
    ys, zs, xs = np.where(g == 2)
    logs = [(xi + LO[0] + 0.5 + off[0], yi + LO[1] + 0.5 + off[1],
             zi + LO[2] + 0.5 + off[2]) for yi, zi, xi in zip(ys, zs, xs)]
    return logs, off, g


def target_angles(x, y, z):
    yaw = math.degrees(math.atan2(-x, z))
    horiz = math.hypot(x, z)
    pitch = math.degrees(math.atan2(1.62 - y, max(horiz, 1e-3)))
    return yaw, pitch


if __name__ == '__main__':
    spec = PSpec(world_seed='51001', resolution=(128, 128))
    env = SurviveDayWrapper(spec.make(), action_repeat=8, strip_reward=True,
                            max_episode_steps=MAX_EPISODE_STEPS)
    try:
        obs = env.reset()
        st = snapshot(obs)
        logs, off, g = extract_logs(obs)
        print('RESET logs', len(logs), 'yaw', st['yaw'], 'pitch', st['pitch'], flush=True)
        if not logs:
            # take a few camera turns to find a frame with logs
            for k in range(24):
                a = dict(env.action_space.no_op()); a['camera'] = np.array([0, -15/8], dtype=np.float32)
                obs, _, _, _ = env.step(a); st = snapshot(obs); logs, off, g = extract_logs(obs)
                if logs: break
            print('AFTER SCAN logs', len(logs), 'yaw', st['yaw'], flush=True)
        if logs:
            # nearest log
            target = min(logs, key=lambda p: p[0]*p[1]+p[2]*p[2] if False else (p[0]**2+p[2]**2+0.25*p[1]**2))
            # use the lowest log in that x,z column, to aim at a low trunk
            tx, tz = target[0], target[2]
            same = [p for p in logs if abs(p[0]-tx) < .01 and abs(p[2]-tz) < .01]
            aim = min(same, key=lambda p: p[1])
            yaw_t, pitch_t = target_angles(aim[0], aim[1], aim[2])
            dy = (yaw_t - st['yaw'] + 180) % 360 - 180
            dp = pitch_t - st['pitch']
            print('TARGET', aim, 'target yaw/pitch', yaw_t, pitch_t, 'delta', dy, dp, flush=True)
            a = dict(env.action_space.no_op())
            a['camera'] = np.array([dp/8, dy/8], dtype=np.float32)
            obs, _, _, _ = env.step(a); st = snapshot(obs)
            logs, off, g = extract_logs(obs)
            print('AFTER AIM yaw/pitch', st['yaw'], st['pitch'], 'ray', obs.get('priv_ray'), flush=True)
            np.savez_compressed('data/woodvision/smoke/aim_51001.npz',
                                image=np.asarray(obs['pov']), grid=np.asarray(obs['wood_grid']),
                                grid_offset=off, yaw=st['yaw'], pitch=st['pitch'], x=st['x'],
                                y=st['y'], z=st['z'], ray=np.asarray(obs.get('priv_ray')))
            Image.fromarray(np.asarray(obs['pov'])).save('data/woodvision/smoke/aim_51001.png')
    finally:
        env.close()
