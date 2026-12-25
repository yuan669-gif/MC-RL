"""Offline regression checks for the frozen agent and independent observer (WSL)."""
import sys

from run_wood_navigation import CODE, WEIGHTS, guard


def main():
    guard()
    sys.argv.extend(['--code-dir', str(CODE)])
    from day_chain import AgentEnvView, Observer, load_day_agent
    from benchmark_wood import torch
    from final_bc_wood.mock_env import MockSurviveEnv
    from wood_exploration import Exploration
    import numpy as np

    torch.set_num_threads(1)
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    frame[36:38, 30:36] = [230, 95, 12]
    route = Exploration()
    state = dict(air=300, x=0, z=0, yaw=0, pitch=0)
    assert route.hazard(frame, state, 0, {}) == 'back'
    frame.fill(0)
    assert [route.hazard(frame, state, tick, {}) for tick in range(8, 48, 8)] == ['turn_right_big']*4+[None]
    assert route.search(frame, state, 639, 0, {}) is None
    for i in range(11):
        state['yaw'] = 30*i
        assert route.search(frame, state, 640+i*8, 0, {}) == 'turn_right_big'
    state['yaw'] = 330
    frame[16:33, 24:40] = [40, 100, 20]
    assert route.search(frame, state, 728, 0, {}) == 'forward'
    assert route.search(frame, state, 736, 734, {}) is None

    agent = load_day_agent(WEIGHTS)
    env = MockSurviveEnv(privileged=False, action_repeat=1)
    obs = env.reset()
    observer = Observer(obs)
    view = AgentEnvView(env)
    # Inject logs only into this mock inventory to isolate the handoff.
    env.inv['log'] = 3
    obs = env._obs()
    observer.step(obs, 'noop', False)
    for _ in range(160):
        action = agent(obs, view)
        obs, _, done, _ = env.step(action)
        observer.step(obs, agent.pending, done, action)
    assert observer.tasks['tools'].complete and observer.tasks['craft'].complete, observer.marks()
    assert agent.phase == 'survival'
    assert observer.mining['sword_hits'] == 0
    # Force both mining macros and simulate a delayed or ignored switch.
    for macro in ('dig_down', 'chop'):
        agent.queue.clear()
        agent.choose = lambda observation, state: macro
        env.hand = 'wooden_sword'
        obs = env._obs()
        for i in range(9):
            action = agent(obs, view)
            assert not action['attack']
            if i == 0:
                assert action['equip'] == 'air'
            if i == 8:
                assert action['equip'] == 'wooden_pickaxe'
        env.hand = 'air'
        assert agent(env._obs(), view)['attack']
        env.hand = 'wooden_sword'
        assert not agent(env._obs(), view)['attack']
    del agent.choose
    obs = env.reset()
    agent(obs, AgentEnvView(env))
    assert agent.phase == 'wood' and agent.mem.table_pos is None and agent.dig_origin is None
    assert agent.waiting_for_hand == 0
    env.close()
    print('DAY_CHECK_OK')


if __name__ == '__main__':
    main()
