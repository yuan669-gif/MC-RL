"""Extra recipe after the first pick and sword. Leave a stick for torches."""
def spare_recipe(s,target=2):
    if not 1<=s['wooden_pickaxe']<target or not s['wooden_sword'] or s.get('table_near',0)<=.5:
        return None
    needed=3+2*int(s['stick']<3)
    if s['planks']+4*s['log']<needed:return None
    if s['planks']<needed:return 'craft_planks'
    if s['stick']<3:return 'craft_stick'
    return 'craft_pickaxe'

if __name__=='__main__':
    s=dict(wooden_pickaxe=1,wooden_sword=1,table_near=1,stick=1,planks=1,log=0)
    assert spare_recipe(s) is None
    s.update(log=1)
    assert spare_recipe(s)=='craft_planks'
    s.update(log=0,planks=5)
    assert spare_recipe(s)=='craft_stick'
    s.update(stick=5,planks=3)
    assert spare_recipe(s)=='craft_pickaxe'
    s.update(stick=3,planks=0,wooden_pickaxe=2)
    assert spare_recipe(s) is None
    print('SPARE_OK')
