import sys,unittest,numpy as np,tempfile,json
from pathlib import Path
from lxml import etree
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from collect_hard_terrain import hard_decorations,choose_ground
from mc_rl.privileged import GRID_CELLS,grid_index
from train_hard_terrain import sample,terrain_rank,episodes
class HardTerrainTests(unittest.TestCase):
    def test_scene_contains_requested_snow_and_stone(self):
        self.assertIn('type="snow"',hard_decorations(7200));self.assertIn('type="stone"',hard_decorations(7201));etree.fromstring(('<root>'+hard_decorations(7200)+'</root>').encode())
    def test_sampling_covers_hard_real_and_replay(self):
        roles=np.repeat(['snow','rock','real','replay'],3);d=dict(role=roles,label=np.tile([0,1,2],4),world=roles.copy());ids=sample(d,np.random.default_rng(1),np.ones((12,3))/3);self.assertEqual(len(ids),80);self.assertEqual({role:int((roles[ids]==role).sum()) for role in set(roles)},dict(snow=20,rock=20,real=24,replay=16))
    def test_snow_layer_is_walkable_training_spawn(self):
        grid=np.ones(GRID_CELLS,np.int8);grid[grid_index(3,-1,0)]=4;grid[grid_index(3,0,0)]=11;priv=dict(grid=grid,grid_offset=(0,0,0));point=choose_ground(dict(x=.5,y=64.125,z=.5),priv,2.5,4.)
        self.assertIsNotNone(point);self.assertEqual(point['y'],64.125)
    def test_retention_loading_never_reads_old_natural_tests(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);run=root/'run';parent=root/'parent';pair=root/'pair';base=root/'base'
            for path in [run,parent,pair,base/'data/flat/test',base/'data/natural/test']:path.mkdir(parents=True,exist_ok=True)
            (run/'experiment.json').write_text(json.dumps(dict(parent_run=str(parent),excluded_natural_test_worlds=[6560])))
            (parent/'experiment.json').write_text(json.dumps(dict(parent_run=str(pair))))
            (pair/'experiment.json').write_text(json.dumps(dict(base_run=str(base))))
            data=dict(pov=np.zeros((1,64,64,3),np.uint8),mask=np.zeros((1,64,64),np.uint8),boxes=np.zeros((1,4)),present=np.zeros(1,bool))
            np.savez(base/'data/flat/test/world_6260.npz',**data);np.savez(base/'data/natural/test/world_6560.npz',**data)
            rows=episodes(run,'test',fresh=True);self.assertEqual([e['world'] for e in rows],['world_6260'])
    def test_easy_controlled_scenes_cannot_hide_bad_real_worlds(self):
        def m(r,p):return dict(recall=r,precision=p,true_positive=int(r*100),positive_samples=100,negative_samples=100,background_false_positive_rate=0)
        good=m(1,1);bad=m(0,0);by={s:good for s in ['flat','clutter','slope','natural']};self.assertEqual(terrain_rank(good,by,dict(real=bad,snow=good,rock=good))[0],0)
if __name__=='__main__':unittest.main()
