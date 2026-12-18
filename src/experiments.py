import csv,itertools

def cases(series, full=False):
    if series=='A':
        yield dict(n_ants=1,max_steps=20000)
        for n in (2,3,4): yield dict(n_ants=n,agents_file=f'data/overlap_{n}.csv',max_steps=20000)
    elif series=='B':
        for mask in range(512 if full else 16): yield dict(field_size=3,field_pattern='mask',mask=mask)
        for L,p in itertools.product((3,5,11,21,51) if full else (5,11),(.0,.1,.25,.5,.75,1.) if full else (.1,.5)):
            yield dict(field_size=L,black_probability=p,repetitions=1 if p in (0,1) else (100 if full else 3))
        for pattern in ('compact','stripes','checker_matched','cross_matched','random_matched'):
            yield dict(field_size=11,field_count=40,field_pattern=pattern,repetitions=(100 if full else 3) if pattern=='random_matched' else 1)
    elif series=='C':
        for q,R,l,h in itertools.product((1,2,4,8,16,32) if full else (1,4),(3,5) if full else (3,),(5,10,20) if full else (10,),(-3,0,3) if full else (0,)):
            yield dict(perturb_q=q,perturb_radius=R,perturb_l=l,perturb_h=h,repetitions=100 if full else 3)
        if full:
            for u,v in itertools.product(range(-3,4),repeat=2):
                yield dict(perturb_q=1,perturb_radius=3,perturb_l=10,perturb_h=0,perturb_step=15177,perturb_cell_x=u,perturb_cell_y=v)
            for phi in range(104):
                yield dict(perturb_q=1,perturb_radius=3,perturb_l=10,perturb_h=0,perturb_step=15177+phi,perturb_cell_x=0,perturb_cell_y=0)
    elif series=='D':
        r=10 if full else 2
        for x,y,d in itertools.product(range(-r,r+1),range(-r,r+1),range(4)):
            for mode in ((0,) if (x+y)%2 else (0,1)):
                yield dict(n_ants=2,pair_x=x,pair_y=y,pair_d=d,update_mode=mode)
    elif series=='E':
        import math
        for n,p in itertools.product((2,5,10,20,50,100) if full else (5,10),(.01,.05,.1,.25,.5,1) if full else (.1,.5)):
            yield dict(n_ants=n,spawn_size=math.ceil(math.sqrt(n/p)),target_density=p,repetitions=100 if full else 3)
    elif series=='F':
        for n,mode in itertools.product((2,5,10,20) if full else (5,),range(3)):
            yield dict(n_ants=n,spawn_size=4 if n<=16 else 5,update_mode=mode,repetitions=100 if full else 3)
    else: raise ValueError('Unknown series')

def read_cases(path):
    with open(path,newline='',encoding='utf-8-sig') as f:
        for row in csv.DictReader(f): yield {k:v for k,v in row.items() if v!=''}
