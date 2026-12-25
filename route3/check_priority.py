"""Offline boundary checks using the integrated policy, no Minecraft or learning."""
from explore_first import priority_controller


def main():
    Day = priority_controller()
    from check_night import MockSurviveEnv, AgentEnvView, frame, Observer, torch
    torch.set_num_threads(1)
    env = MockSurviveEnv(seed=9321, action_repeat=1, privileged=False)
    view = AgentEnvView(env)
    obs = frame(env.reset())
    s = dict(Observer(obs).last, dist=0, food=20, air=300, life=20, log=0, meat=0)

    def fresh():
        bot = Day()
        assert bot.advance(0, s, False) == 'explore'
        bot.act(obs, view, 0, s)
        return bot

    def recipe(bot, late):
        w = bot.wood
        x = dict(s, log=3, planks=0, stick=0, crafting_table=0, wooden_sword=0,
                 wooden_pickaxe=0, table_near=1)
        for i in range(3):
            assert w._tool_action(x) == 'craft_planks'
            x.update(log=2-i, planks=4*(i+1))
        assert w._tool_action(x) == 'craft_stick'
        x.update(planks=10, stick=4)
        assert w._tool_action(x) == 'craft_table'
        x.update(planks=6, crafting_table=1)
        assert w._tool_action(x) == 'place_table'
        x.update(crafting_table=0)
        w.mem.table_pos = (x['x'],x['y'],x['z'])
        assert w._tool_action(x) == ('craft_pickaxe' if late else 'craft_sword')
        return x

    a = fresh()
    early = dict(s, log=3, dist=6, x=s['x']+6)
    assert a.advance(419, early, False) == 'explore'
    assert a.resume and a.wood.phase == 'wood'
    assert a.advance(950, dict(early,dist=32), False) == 'craft'
    assert a.exploration_return[-1]['reason'] == 'dist32'
    x = recipe(a, False)
    assert a.advance(990, x, True) == 'tools'
    assert a.advance(1010, dict(x, wooden_pickaxe=1, wooden_sword=1, hand='wooden_sword'), True) == 'hunt'

    for tick in (3800, 5999, 6000, 6800, 11001, 11880):
        a = fresh()
        x = dict(s, log=2, dist=35)
        assert a.advance(900, x, False) == 'wood'
        a.wood.pending = 'chop'
        for step in (2400,3200,3360,3480,3600,4200,5999,6000,10000,11000):
            if step < tick:
                assert a.advance(step, x, False) == 'wood'
                assert not a.refuge.seeking and not a.wood.sword_only
        assert a.advance(tick, dict(x, log=3), False) == 'craft'
        assert a.log3_at == tick and a.logs2400 == 2
        assert not a.wood.sword_only
        assert a.advance(tick+1, dict(x, log=3), False) == 'craft'
        late = tick+1 >= 6000
        x = recipe(a, late)
        assert a.advance(tick+52, x, True) == 'tools'
        x.update(wooden_pickaxe=1, wooden_sword=int(not late), hand='air' if late else 'wooden_sword')
        assert a.advance(tick+78, x, True) == ('mine' if late else 'hunt')
        if late:
            assert a.mine_start == tick+78
            assert all(e['start'] == e['end'] for e in a.events if e['phase']=='hunt')
            if tick >= 11000:
                assert a.advance(11999, x, True) == 'mine'
                assert a.advance(12000, x, True) == 'night'
                assert a.advance(12001, x, True) == 'night'
                assert a.reason == 'shelter_deadline'
    for count in (0, 1, 2, 3):
        a = fresh()
        x = dict(s,log=min(count,2))
        assert a.advance(1600, x, False) == 'wood'
        if not count:
            a.trees.observe(1670, s, 'turn_left', dict(yolo_trunk=[2,25,13,53,.72]))
            assert a.trees.first['source'] == 'clear_trunk'
        assert a.advance(2200, x, False) == 'wood'
        assert a.advance(11999, x, False) == 'wood'
        assert a.advance(12000, dict(s,log=count), False) == 'night'
        assert a.night_entry is not None and not a.wood.queue
        assert a.advance(24000, x, False) == 'end'
    a = fresh()
    a.advance(1600, s, False)
    assert a.advance(2199, s, False) == 'wood'
    a.trees.observe(2199, s, 'chop', dict(yolo_trunk=[89,92,128,124,.82]))
    assert a.advance(2200, s, False) == 'night' and a.reason == 'no_tree_seen'
    assert a.trees.handoff == 2200
    a.act(obs, view, 2200, s)
    assert a.summary(2200,s)['tree_search']['early_shelter']==2200
    # A failed first placement has already waited for the drop. Only the
    # second attempt and later should omit the redundant two idle macros.
    floor = dict(s, x=.5, y=67, z=.5, pitch=85, dirt=3, sky=0)
    pit_obs = dict(obs,inventory=dict(obs['inventory'],dirt=3))
    a.night.anchor = (.5,70.,.5)
    a.night.queue.clear()
    a.night.align = None
    attempts = []
    for step in range(2260,2320):
        a.advance(step,floor,False)
        action,macro,row = a.act(pit_obs, view, step, floor)
        if action.get('place')=='dirt':
            attempts.append(step)
            if len(attempts)==2:
                break
    assert attempts == [2284,2301], attempts
    floor['dirt'] = 2
    pit_obs['inventory']['dirt'] = 2
    a.advance(2302,floor,False)
    a.act(pit_obs,view,2302,floor)
    assert a.night.confirmed==2302
    a = fresh()
    a.advance(1600, s, False)
    a.trees.observe(2196, s, 'tree_step', dict(yolo_trunk=[51,36,68,75,.45]))
    assert a.advance(2200, s, False)=='wood' and a.trees.waited
    assert a.advance(2201, dict(s,log=1), False)=='wood'
    assert a.advance(2300, dict(s,log=1), False)=='wood'
    a = fresh()
    a.advance(1600, s, False)
    a.wood.pending = 'chop'
    a.wood.queue = [{}]
    assert a.advance(2200, s, False)=='wood'
    assert a.advance(2300, s, False)=='night'
    a = fresh()
    dry = dict(s, y=68, x=.5, z=.5, sky=1)
    a.advance(1600, dry, False)
    a.refuge.coastal = True
    a.refuge.samples.extend((t,.6,.02) for t in range(800,2000,8))
    a.refuge.stable = 10
    a.refuge.height = 68
    assert a.advance(2000, dry, False)=='wood' and a.refuge.seeking
    a.refuge.inspect = True
    assert a.act(obs,view,2000,dry)[1]=='refuge_scan'
    a.trees.observe(2010,dry,'refuge_scan',dict(yolo_trunk=[40,20,50,46,.70]))
    assert a.advance(2011,dry,False)=='wood' and not a.refuge.seeking
    assert a.advance(2200,dry,False)=='wood'
    a = fresh()
    assert a.advance(2200, dict(s,life=9,log=2), False) == 'night'
    assert a.reason == 'low_health'
    env.close()
    print('PRIORITY_OK')


if __name__ == '__main__':
    main()
