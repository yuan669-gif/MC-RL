"""Hard minimum of four times the original close-range area on every attack."""
from close_hunt import LIMIT, SCALE, distance, make_close_hunter

AREA_MULTIPLIER = 4.0

def in_reach(d):
    # Equivalent to multiplying both required side lengths by two.
    r2=((d['cx']-64)**2+(d['cy']-64)**2)/1024
    d['range_estimate']=distance(d)
    d['box_area']=d['w']*d['h']
    d['min_area']=AREA_MULTIPLIER*(SCALE[d['kind']]/LIMIT)**2*(1+r2)**1.5
    return d['box_area']>=d['min_area']

def make_tight_hunter(vision=None):
    agent=make_close_hunter(vision)
    agent.in_reach=in_reach
    return agent
