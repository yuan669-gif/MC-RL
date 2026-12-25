"""Exercise the ten equipment/consumption paths with a simulated low food bar."""
from hunt_probe import guard, check_food
from final_bc_wood.features import MEAT_ITEMS, snapshot
from final_bc_wood.mock_env import MockSurviveEnv
from final_bc_wood.macros import expand


def main():
    guard()
    check_food()
    env = MockSurviveEnv(action_repeat=8, privileged=False)
    try:
        for item in MEAT_ITEMS:
            env.reset()
            env.inv[item] = 1
            env.food = 15
            obs = env._obs()
            for name in ('equip_meat', 'eat'):
                for step in expand(name, snapshot(obs), 8):
                    action = env.action_space.no_op()
                    action.update(step)
                    obs, _, done, _ = env.step(action)
                    assert not done
                if name == 'equip_meat':
                    assert snapshot(obs)['hand'] == item
            assert snapshot(obs)['food'] > 15 and snapshot(obs)['meat'] == 0
    finally:
        env.close()
    print('MOCK_MEALS_OK', len(MEAT_ITEMS))


if __name__ == '__main__':
    main()
