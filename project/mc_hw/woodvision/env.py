"""Native-resolution MineRL environment with wide teacher-only geometry."""
import numpy as np
from minerl.herobraine.hero.handlers.translation import TranslationHandler
from minerl.herobraine.hero import spaces
from minerl.herobraine.hero.handlers import ObservationFromCurrentLocation

from mc_rl.features import snapshot
from mc_rl.privileged import _build_handlers, encode_block, extract
from survive_day.constants import MAX_EPISODE_STEPS
from survive_day.survive_specs import SurviveDayEnvSpec
from survive_day.wrappers import SurviveDayWrapper

from .config import GRID_CELLS, GRID_MAX, GRID_MIN


class WideGrid(TranslationHandler):
    """Same block codes as mc_rl.privileged but a wider label-only grid."""
    name = 'wood_grid'

    def __init__(self):
        super().__init__(spaces.Box(low=0, high=16, shape=(GRID_CELLS,), dtype=np.int8))

    def to_string(self):
        return self.name

    def xml_template(self):
        return ('<ObservationFromGrid><Grid name="wood_grid">'
                f'<min x="{GRID_MIN[0]}" y="{GRID_MIN[1]}" z="{GRID_MIN[2]}"/>'
                f'<max x="{GRID_MAX[0]}" y="{GRID_MAX[1]}" z="{GRID_MAX[2]}"/>'
                '</Grid></ObservationFromGrid>')

    def from_hero(self, info):
        cells = info.get('wood_grid')
        out = np.zeros(GRID_CELLS, dtype=np.int8)
        if cells:
            out[:min(len(cells), GRID_CELLS)] = [encode_block(c) for c in cells[:GRID_CELLS]]
        return out


class WoodSpec(SurviveDayEnvSpec):
    def create_observables(self):
        # The standard location observation is already part of the parent spec.
        ray_cls = _build_handlers()[2]
        return super().create_observables() + [WideGrid(), ray_cls()]


def make_wood_env(seed, action_repeat=8, resolution=(128, 128)):
    """Build one privileged environment.  Detector inference never imports this."""
    spec = WoodSpec(world_seed=str(seed), resolution=resolution)
    env = SurviveDayWrapper(spec.make(), action_repeat=action_repeat, strip_reward=True,
                            max_episode_steps=MAX_EPISODE_STEPS)
    return env


def frame_state(obs):
    s = snapshot(obs)
    return dict(yaw=float(s['yaw']), pitch=float(s['pitch']), x=float(s['x']),
                y=float(s['y']), z=float(s['z']))


def frame_grid(obs):
    return np.asarray(obs['wood_grid'], dtype=np.uint8).reshape(-1)
