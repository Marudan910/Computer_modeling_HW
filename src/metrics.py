import math
from collections import Counter

def metrics(agents,initial,previous,window):
    n=len(agents); cx=sum(a[0] for a in agents)/n; cy=sum(a[1] for a in agents)/n
    msd=sum((a[0]-b[0])**2+(a[1]-b[1])**2 for a,b in zip(agents,initial))/n
    rg=math.sqrt(sum((a[0]-cx)**2+(a[1]-cy)**2 for a in agents)/n)
    v=[((a[0]-b[0])/window,(a[1]-b[1])/window) for a,b in zip(agents,previous)] if window else []
    speed=sum(math.hypot(*a) for a in v)
    phi=math.hypot(sum(a[0] for a in v),sum(a[1] for a in v))/speed if speed else None
    return dict(msd=msd,gyration_radius=rg,polarization=phi,mean_speed=speed/n if window else None)
