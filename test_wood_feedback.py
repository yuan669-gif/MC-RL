import importlib.util
from pathlib import Path
import unittest

path = Path(__file__).parent / 'experiments/wood_feedback_20261210/code/final_bc_wood/wood_feedback.py'
spec = importlib.util.spec_from_file_location('feedback', path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)

class FeedbackTests(unittest.TestCase):
    def state(self, **kw):
        return dict(log=kw.get('log', 0), dirt=kw.get('dirt', 0), cobblestone=0)

    def test_stalled_swing_is_bounded(self):
        f=module.WoodFeedback(); s=self.state()
        self.assertEqual(f.filter('chop',s,0,None),'chop')
        for t in (48,96,144): self.assertEqual(f.filter('chop',s,t,'chop'),'chop')
        self.assertEqual(f.filter('chop',s,192,'chop'),'back')
        self.assertEqual(f.reason,'no_log_progress')
        self.assertEqual([f.filter('chop',s,t,'back') for t in (200,208,216)],
                         ['look_level','turn_right_big','forward'])

    def test_real_logs_reset_budget(self):
        f=module.WoodFeedback(); f.filter('chop',self.state(),0,None)
        for t in (48,96,144):f.filter('chop',self.state(),t,'chop')
        self.assertEqual(f.filter('chop',self.state(log=1),192,'chop'),'chop')
        self.assertEqual(f.swing_ticks,0)
        self.assertEqual(f.recoveries,0)

    def test_dirt_feedback_recovers(self):
        f=module.WoodFeedback();f.filter('chop',self.state(),0,None)
        self.assertEqual(f.filter('chop',self.state(dirt=1),48,'chop'),'back')
        self.assertEqual(f.reason,'wrong_material')

    def test_camera_does_not_erase_stall(self):
        f=module.WoodFeedback();f.filter('chop',self.state(),0,None)
        f.filter('look_level',self.state(),144,'chop')
        f.filter('chop',self.state(),152,'look_level')
        self.assertEqual(f.filter('chop',self.state(),200,'chop'),'back')

    def test_drop_pickup_on_walk_does_not_trigger(self):
        f=module.WoodFeedback();f.filter('forward',self.state(),0,None)
        self.assertEqual(f.filter('forward',self.state(dirt=1),8,'forward'),'forward')

if __name__=='__main__':unittest.main()
