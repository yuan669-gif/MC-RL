import socket,unittest
from mc_rl.training_runtime import reset_with_retry
class RetryTests(unittest.TestCase):
 def test_start_timeout_retries_same_seed(self):
  class Env:
   calls=0;closed=0
   def reset(self,task,seed):
    self.calls+=1
    assert seed==2002
    if self.calls<3:raise socket.timeout()
    return 'ok'
   def close(self):self.closed+=1
  env=Env();self.assertEqual(reset_with_retry(env,'hunt',2002),'ok');self.assertEqual(env.closed,2)
 def test_retry_bound_and_non_network_errors(self):
  class Env:
   calls=0
   def reset(self,*args):self.calls+=1;raise socket.timeout()
   def close(self):pass
  env=Env()
  with self.assertRaises(socket.timeout):reset_with_retry(env,'hunt',1)
  self.assertEqual(env.calls,3)
  class Bad(Env):
   def reset(self,*args):self.calls+=1;raise ValueError('invalid mission')
  env=Bad()
  with self.assertRaises(ValueError):reset_with_retry(env,'hunt',1)
  self.assertEqual(env.calls,1)
