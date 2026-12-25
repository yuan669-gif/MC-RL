"""Hunting-only evidence gate; inputs are learned RGB scores and standard state."""
class HuntEvidenceGuard:
 def __init__(self):self.reset()
 def reset(self):self.visible_run=0;self.ready_run=0;self.reason='uninitialized';self.last_attack=-1000
 def decide(self,action,visible,ready,tick,tracker,current_pitch=0.):
  self.visible_run=self.visible_run+1 if visible else 0
  self.ready_run=self.ready_run+1 if visible and ready else 0
  self.reason='allowed'
  if action=='attack':
   if self.ready_run<2 or tick-self.last_attack<16:
    self.reason='attack_unconfirmed';return 'aim_right' if (tick//16)%2==0 else 'aim_left'
   self.last_attack=tick;return action
  if action in ('forward','forward_jump','sprint_jump'):
   # A phase prediction or an expired memory is never evidence of a current target.
   if self.visible_run<2:
    self.reason='no_visible_target';return 'look_level' if abs(current_pitch)>30 else 'turn_right'
  return action
