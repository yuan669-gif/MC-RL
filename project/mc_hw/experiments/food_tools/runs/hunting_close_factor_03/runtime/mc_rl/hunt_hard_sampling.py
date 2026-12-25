"""Teacher-only close aim and reach-boundary sampling."""
def curriculum(tick):
 if tick>=1440:return 2.2,0.,True
 desired=(1.05,2.2,3.0,3.5)[(tick//360)%4]
 phase=tick%360
 offset=0. if phase<120 else (-10.,0.,10.,-5.,0.,5.)[((phase-120)//40)%6]
 return desired,offset,False
