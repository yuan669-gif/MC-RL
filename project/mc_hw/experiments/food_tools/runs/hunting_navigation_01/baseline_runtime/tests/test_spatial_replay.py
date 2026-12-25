import sys,json,tempfile,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from eval_hunt_spatial import replay_summary,replay_complete
from mc_rl.render import save_replay
class ReplayTests(unittest.TestCase):
 def test_summary_serializes_and_roundtrips_without_observation_arrays(self):
  row=dict(seed=1,ticks=12,meat_gain=0.,attacks=0)
  state=dict(life=np.float32(20),food=np.float32(20),alive=np.float32(1),pov=np.zeros((64,64,3),np.uint8))
  summary=replay_summary(row,state);json.dumps(summary);self.assertNotIn('pov',summary)
  with tempfile.TemporaryDirectory() as out:
   self.assertFalse(replay_complete(out,1))
   save_replay(out,'spatial_1',dict(frames=np.zeros((1,64,64,3),np.uint8),trace=[],episode=summary,seed=1))
   self.assertTrue(replay_complete(out,1))
 def test_partial_output_does_not_count_as_completed_episode(self):
  with tempfile.TemporaryDirectory() as out:
   folder=Path(out)/'replays';folder.mkdir();(folder/'spatial_1.npz').write_bytes(b'incomplete')
   self.assertFalse(replay_complete(out,1))
