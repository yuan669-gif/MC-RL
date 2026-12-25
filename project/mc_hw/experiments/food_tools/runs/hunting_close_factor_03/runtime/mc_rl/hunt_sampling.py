"""Teacher-only sampling schedule; never used by the deployed policy."""
def curriculum(tick):
 if tick>=960:return 2.2,0.,True
 stage=(tick//320)%3
 desired=(1.05,2.2,4.0)[stage]
 # First settle distance, then vary view at the same requested distance.
 phase=tick%320
 offset=0. if phase<160 else (-20.,0.,20.,0.)[((phase-160)//40)%4]
 return desired,offset,False
