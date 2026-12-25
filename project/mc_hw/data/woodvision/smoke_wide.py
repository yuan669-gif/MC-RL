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

    def to_string(self):
        return self.name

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


if __name__ == '__main__':
    spec = PSpec(world_seed='51001', resolution=(128, 128))
    env = SurviveDayWrapper(spec.make(), action_repeat=8, strip_reward=True,
                            max_episode_steps=MAX_EPISODE_STEPS)
    try:
        obs = env.reset()
        st = snapshot(obs)
        g = np.asarray(obs['wood_grid']).reshape(-1)
        loc = obs['location_stats']
        px = float(np.asarray(loc['xpos']).reshape(-1)[0])
        py = float(np.asarray(loc['ypos']).reshape(-1)[0])
        pz = float(np.asarray(loc['zpos']).reshape(-1)[0])
        offset = np.array([np.floor(px) - px, np.floor(py) - py, np.floor(pz) - pz])
        print('SH', SH, 'N', N, 'nonzero', int((g != 1).sum()),
              'logs', int((g == 2).sum()), 'offset', offset,
              'yaw', st['yaw'], 'pitch', st['pitch'], 'pos', px, py, pz, flush=True)
        np.savez_compressed('data/woodvision/smoke/wide_start_51001.npz',
                            image=np.asarray(obs['pov']), grid=g, grid_offset=offset,
                            yaw=st['yaw'], pitch=st['pitch'], x=px, y=py, z=pz)
        Image.fromarray(np.asarray(obs['pov'])).save('data/woodvision/smoke/wide_start_51001.png')
    finally:
        env.close()
