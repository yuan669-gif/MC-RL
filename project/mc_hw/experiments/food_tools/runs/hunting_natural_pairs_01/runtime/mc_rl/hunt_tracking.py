"""Bounded RGB patch tracking after a predicted in-range attack; no entity APIs."""
import math
import cv2
import numpy as np

def wrap(value):return (value+180.)%360.-180.
class HuntTracker:
 def __init__(self,lifetime=160):self.lifetime=lifetime;self.reset()
 def reset(self):
  self.template=None;self.until=-1;self.yaw=0.;self.pitch=0.;self.last_match=-1;self.reason='inactive';self.confidence=0.;self.offset=None
 def arm(self,image,state,tick):
  im=np.asarray(image,dtype=np.uint8);self.template=im[24:40,24:40].copy()
  self.until=tick+self.lifetime;self.yaw=state['yaw'];self.pitch=state['pitch'];self.last_match=tick;self.reason='attack_anchor';self.confidence=1.;self.offset=(0.,0.)
 def match(self,image):
  if self.template is None or float(self.template.std())<8:return None
  # Ignore the crosshair so it cannot become the tracked target.
  mask=np.ones((16,16),dtype=np.uint8);mask[5:11,5:11]=0
  scores=cv2.matchTemplate(np.asarray(image,dtype=np.uint8),self.template,cv2.TM_CCOEFF_NORMED,mask=mask)
  scores=np.nan_to_num(scores,nan=-1.,posinf=-1.,neginf=-1.)
  y,x=np.unravel_index(int(scores.argmax()),scores.shape);best=float(scores[y,x])
  alternative=scores.copy();alternative[max(0,y-7):y+8,max(0,x-7):x+8]=-1.
  if best<.65 or best-float(alternative.max())<.025:return None
  return x+8.-32.,y+8.-32.,best
 def action(self,image,state,tick):
  if tick>=self.until:self.reason='expired';self.offset=None;return None
  matched=self.match(image)
  if matched is not None:
   dx,dy,score=matched;self.offset=(dx,dy);self.confidence=score;self.last_match=tick;self.reason='rgb_reacquired'
   self.yaw=state['yaw']+math.degrees(math.atan(dx/45.7));self.pitch=float(np.clip(state['pitch']+math.degrees(math.atan(dy/45.7)),-35,55))
   if dx < -4:return 'aim_left'
   if dx > 4:return 'aim_right'
   if dy < -5:return 'aim_up'
   if dy > 5:return 'aim_down'
   return 'forward'
  # Missing target: search locally around its last inferred bearing, never force forward.
  self.reason='local_reacquire';self.confidence=0.;self.offset=None
  elapsed=max(0,tick-self.last_match);sweep=(0.,15.,-15.,30.,-30.)[min(4,elapsed//24)]
  delta=wrap(self.yaw+sweep-state['yaw'])
  if abs(delta)>4:return 'aim_right' if delta>0 else 'aim_left'
  if abs(state['pitch']-self.pitch)>5:return 'aim_down' if state['pitch']<self.pitch else 'aim_up'
  # Continue a small local scan rather than walking away from the last target.
  return 'aim_right' if (elapsed//16)%2==0 else 'aim_left'
