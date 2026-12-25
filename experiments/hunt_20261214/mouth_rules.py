"""Local decisions at an exposed opening. Input cells are teacher-only."""
DIR=((0,1),(-1,0),(0,-1),(1,0))
FLOOR=(2,4,5,6,10)

def inspect_mouth(cell,i,underground):
    dx,dz=DIR[i]
    def at(j,h,lateral=0):
        return cell(j*dx-lateral*dz,h,j*dz+lateral*dx)
    def safe(j):
        if at(j,-1) not in FLOOR or at(j,2) in (7,8,9):return False
        return not any(cell(j*dx+x,h,j*dz+z) in (7,8)
                       for x,z in DIR+((0,0),) for h in (-1,0,1))
    def clear(j):
        return all(at(j,h)==1 for h in (0,1))
    if not clear(1):return 'normal'
    if not safe(1):
        # A supported one-block stair is allowed, an open shaft is not.
        if at(1,-1)==1 and at(1,-2) not in FLOOR:return 'drop'
        if any(at(1,h) in (7,8) for h in (-1,2)):return 'fluid'
    if not underground:return 'normal'
    # A two-high one-wide artificial tunnel alone is not an opening.
    if not (at(1,2)==1 or any(at(1,0,k)==at(1,1,k)==1 for k in (-1,1))):
        return 'normal'
    if not safe(1):return 'unsafe'
    if any(at(2,h)==6 for h in (0,1)) and safe(2):return 'coal'
    return 'empty'

def detour(course,t,yaw):
    # Respect an edge turn even when Course.steer hasn't seen four stalls yet.
    course.previous=None
    course.stalls=0
    course.failures+=1
    course.offset=(yaw-course.main+90+180)%360-180
    course.until=t+48

def check_rules():
    for i,(x,z) in enumerate(DIR):
        cells={}
        def cell(a,h,b):return cells.get((a,h,b),5)
        for h in range(3):cells[x,h,z]=1
        assert inspect_mouth(cell,i,False)=='normal'
        assert inspect_mouth(cell,i,True)=='empty'
        cells[2*x,0,2*z]=6
        assert inspect_mouth(cell,i,True)=='coal'
        for code in (7,8):
            cells[x-z,0,z+x]=code
            assert inspect_mouth(cell,i,True)=='unsafe'
        cells.clear()
        for h in range(-2,2):cells[x,h,z]=1
        assert inspect_mouth(cell,i,False)=='drop'
        cells[x,-1,z]=5
        assert inspect_mouth(cell,i,True)=='normal'

if __name__=='__main__':
    check_rules()
    print('MOUTH_RULES_OK')
