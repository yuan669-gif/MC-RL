"""Bounded spatial pursuit controller; no privileged observations or kill claims."""
import math
from collections import deque

def clamp(value,lo,hi):return max(lo,min(hi,value))
class PursuitController:
 def __init__(self):self.reset()
 def reset(self):
  self.last_attack=-1000;self.pickup_deadline=-1;self.pickup_moves=0;self.item_run=0;self.last_kind=None;self.kind_run=0;self.errors=deque(maxlen=6);self.last_servo=False;self.blocked_until=-1;self.reason='search';self.previous_meat=None;self.move_budget=0;self.move_window=0
 def search(self,pitch):return ('look_level' if abs(pitch)>30 else 'turn_right',0.,0.)
 def decide(self,tick,confidence,kind,kind_confidence,center,ready,pitch,meat):
  if self.previous_meat is not None and meat>self.previous_meat:
   self.reset();self.previous_meat=meat;self.reason='inventory_gain';return self.search(pitch)
  self.previous_meat=meat
  if tick<self.blocked_until:self.reason='reject_cooldown';return self.search(pitch)
  if confidence<.65 or kind_confidence<.7:
   self.errors.clear();self.last_servo=False;self.item_run=0;self.kind_run=0;self.last_kind=None;self.reason='uncertain_target';return self.search(pitch)
  if self.last_kind is not None and self.last_kind!=kind:self.errors.clear();self.last_servo=False
  self.kind_run=self.kind_run+1 if self.last_kind==kind else 1;self.last_kind=kind
  if kind=='item':
   self.item_run+=1
   if tick>self.pickup_deadline or self.item_run<2:
    self.reason='item_without_bounded_attack_context';return self.search(pitch)
   if self.pickup_moves>=24:
    self.blocked_until=tick+96;self.reason='pickup_no_inventory_progress';return self.search(pitch)
  else:self.item_run=0
  x,y=center;ex=math.degrees(math.atan((x-.5)*2*math.tan(math.radians(65))));ey=math.degrees(math.atan((y-.5)*2*math.tan(math.radians(65))));error=math.hypot(ex,ey)
  if self.last_servo:self.errors.append(error)
  # Reject a servo loop only after repeated interventions fail to reduce its own image error.
  if len(self.errors)==6 and self.errors[-1]>=self.errors[0]*.9:
   self.errors.clear();self.last_servo=False;self.blocked_until=tick+96;self.reason='aim_no_progress';return self.search(pitch)
  # Keep fifth-round readiness, but require an actual animal candidate near the crosshair.
  if kind=='animal' and self.kind_run>=2 and ready and abs(x-.5)<=.07 and abs(y-.5)<=.08 and tick-self.last_attack>=16:
   self.last_attack=tick
   # A burst of false attacks cannot extend the pickup window forever.
   if tick>self.pickup_deadline:self.pickup_deadline=tick+192;self.pickup_moves=0
   self.errors.clear();self.last_servo=False;self.reason='aligned_ready_attack';return 'attack',0.,0.
  if abs(ex)>5 or abs(ey)>6:
   dyaw=clamp(ex*.35,-5.,5.) if abs(ex)>5 else 0.
   dpitch=clamp(ey*.35,-5.,5.) if abs(ey)>6 else 0.;dpitch=clamp(pitch+dpitch,-35.,70.)-pitch
   if abs(dyaw)<.1 and abs(dpitch)<.1:
    self.blocked_until=tick+96;self.reason='pitch_limit_without_progress';return self.search(pitch)
   self.last_servo=True;self.reason='adaptive_two_axis_aim';return 'hunt_servo',dyaw,dpitch
  self.last_servo=False;self.errors.clear()
  if self.kind_run<2:self.reason='confirm_target';return 'noop',0.,0.
  # Advance in small measured bursts, regardless of the unreliable scalar range prediction.
  if tick-self.move_window>=32:self.move_window=tick;self.move_budget=0
  if self.move_budget>=24:self.reason='advance_budget_pause';return 'noop',0.,0.
  self.move_budget+=1
  if kind=='item':self.pickup_moves+=1
  self.reason='centered_short_step';return 'tree_step',0.,0.
