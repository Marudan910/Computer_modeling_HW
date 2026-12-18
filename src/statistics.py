import math

def wilson(success,n,z=1.95996398454):
    if not n: return None,None
    p=success/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; m=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,c-m),min(1,c+m)

def kaplan_meier(observations):
    # (detection time or censoring time, event observed)
    risk=len(observations); survival=1.; out=[dict(time=0,survival=1.,risk=risk,events=0,censored=0)]
    for t in sorted(set(t for t,e in observations)):
        d=sum(a==t and e for a,e in observations); c=sum(a==t and not e for a,e in observations)
        survival*=1-d/risk; out.append(dict(time=t,survival=survival,risk=risk,events=d,censored=c)); risk-=d+c
    return out

def exponent(history):
    import numpy as np
    # Predeclared late-time fit; not a proof of asymptotic scaling.
    K=history[-1]['step']; pts=[(r['step'],r['msd']) for r in history if r['step']>=K/10 and r['step']>0 and r['msd']>0]
    if len(pts)<3: return None
    a=np.log(np.array(pts)); return float(np.polyfit(a[:,0],a[:,1],1)[0])

def lag_msd(trajectory,stride):
    """Late-half time-averaged MSD with logarithmically spaced lags."""
    import numpy as np
    a=np.asarray(trajectory,dtype=np.float64)[:,:,:2]
    a=a[len(a)//2:]; n=len(a)
    if n<12: return []
    lags=np.unique(np.geomspace(1,max(1,n//4),32).astype(int))
    return [dict(lag=int(l*stride),msd=float(np.mean(np.sum((a[l:]-a[:-l])**2,axis=2))),origins=n-int(l)) for l in lags]

def fit_scaling(rows):
    import numpy as np
    pts=[(r['lag'],r['msd']) for r in rows if r['lag']>=104 and r['msd']>0]
    if len(pts)<5: return dict(lag_exponent=None,lag_fit_r2=None,lag_fit_min=None,lag_fit_max=None)
    x,y=np.log(np.asarray(pts)).T; a,b=np.polyfit(x,y,1); ss=np.sum((y-y.mean())**2)
    return dict(lag_exponent=float(a),lag_fit_r2=float(1-np.sum((y-a*x-b)**2)/ss) if ss else None,lag_fit_min=pts[0][0],lag_fit_max=pts[-1][0])
