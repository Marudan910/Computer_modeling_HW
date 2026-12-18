import random
from src.model import Model
from src.highway import Detector

def test_reverse():
    for mode in range(3):
        m=Model({(0,0),(2,3)},[(0,0,0),(0,0,1),(2,3,2)],mode); key=m.key(); rng=random.Random(3); orders=[]
        for _ in range(1000): orders.append(m.step(rng)[1])
        for o in reversed(orders): m.reverse(o)
        assert m.key()==key

def test_overlap():
    m=Model(set(),[(0,0,0)]*2); key=m.key()
    for _ in range(4): m.step()
    assert m.key()==key

def test_parity_and_modes():
    ms=[Model(set(),[(0,0,0),(1,0,1)],i) for i in range(3)]; rng=random.Random(4)
    for k in range(1000):
        for m in ms: m.step(rng); assert len(m.black)%2==0
        assert ms[0].key()==ms[1].key()==ms[2].key()

def test_highway():
    m=Model(set(),[(0,0,0)]); d=Detector()
    for k in range(15000):
        a=m.agents[0]; c,_=m.step(); d.add(k+1,a,c[0],m.agents[0])
    r=d.report(); assert r['period']==104 and abs(r['dx'])==abs(r['dy'])==2

def test_original_lab():
    m=Model(set(),[(0,0,0)])
    for _ in range(10497): m.step()
    assert m.agents==[(-25,0,3)] and len(m.black)==775

def test_symmetries():
    a=Model({(0,0),(2,1)},[(0,0,0),(2,1,2)])
    b=Model({(-y+7,x-3) for x,y in a.black},[(-y+7,x-3,(d-1)%4) for x,y,d in a.agents])
    for _ in range(200): a.step(); b.step()
    assert b.black=={(-y+7,x-3) for x,y in a.black}
    assert b.agents==[(-y+7,x-3,(d-1)%4) for x,y,d in a.agents]

def test_statistics():
    from src.statistics import wilson,kaplan_meier
    lo,hi=wilson(80,100); assert .70<lo<.73 and .86<hi<.89
    r=kaplan_meier([(1,True),(2,False),(3,True)]); assert abs(r[1]['survival']-2/3)<1e-12 and r[-1]['survival']==0

def test_odd_overlap():
    a=Model(set(),[(0,0,0)]); b=Model(set(),[(0,0,0)]*3)
    for _ in range(1000): a.step(); b.step()
    assert a.black==b.black and b.agents==a.agents*3

def test_exact_long_cycle():
    from src.cycles import ExactCycle
    m=Model(set(),[(0,0,0),(-2,-2,1)],1); c=ExactCycle(m)
    for _ in range(7000):
        m.step(); p=c.add(m)
        if p: break
    assert p==2304

def test_short_period_minimum():
    d=Detector(interval=1,min_observation=1040)
    for k in range(1,1040):
        a=(k//2,k//2,k%2); d.add(k,a,0,(0,0,0))
    assert d.report()['period'] is None

def test_lag_msd_ballistic():
    from src.statistics import lag_msd,fit_scaling
    r=fit_scaling(lag_msd([[(k,0,1)] for k in range(5000)],10))
    assert abs(r['lag_exponent']-2)<1e-10

def test_matched_fields():
    from src.initial_conditions import make
    for p in ('compact','stripes','checker_matched','cross_matched','random_matched'):
        b,a=make(dict(field_size=11,black_probability=0,n_ants=1,field_pattern=p,field_count=40),random.Random(42))
        assert len(b)==40

def test_all_selected_exact_cycles():
    from src.cycles import ExactCycle
    for x,y,d,mode,p in [(-2,-1,2,0,24),(-2,-1,0,0,432),(-2,2,1,1,800),(-2,-2,1,1,2304)]:
        m=Model(set(),[(0,0,0),(x,y,d)],mode); c=ExactCycle(m)
        for k in range(1,p+1):
            m.step(); assert c.add(m)==(p if k==p else None)

def test_detector_maintains_and_interrupts():
    d=Detector(max_period=20,repeats=3,interval=1,min_observation=20)
    for k in range(1,21):
        old=(k-1,0,(k-1)%2); d.add(k,old,0,(k,0,k%2))
    assert d.report()['period']==2
    d.add(21,(20,0,0),1,(21,0,1)); assert d.interruptions==1 and d.report()['period'] is None

def test_independent_control_single():
    import csv
    from src.solver import run
    with open('data/dataset.csv') as f: cfg={r['parameter']:r['value'] for r in csv.DictReader(f)}
    cfg.update(independent_control=1,max_steps=1200)
    s,a,h,m=run(cfg)
    assert all(r['interaction_distance']==0 and r['delta_highway']==0 for r in h)

def test_research_design():
    from src.research import research_cases
    assert sum(c.get('repetitions',1) for c in research_cases('E','full'))==560
    assert sum(c.get('repetitions',1) for c in research_cases('G','full'))==100
    assert sum(c.get('repetitions',1) for c in research_cases('F','full'))==120


def test_packed_coordinate_keys_are_unique_on_grid():
    from src.solver import _coord_key
    values = [_coord_key(x, y) for x in range(-20, 21) for y in range(-20, 21)]
    assert len(values) == len(set(values))


def test_sampled_jaccard_is_reported_correctly():
    import csv
    from src.solver import run
    with open('data/dataset.csv') as f:
        cfg = {r['parameter']: r['value'] for r in csv.DictReader(f)}
    cfg.update(n_ants=5, spawn_size=8, max_steps=1500, jaccard_sample_agents=3)
    summary, agents, history, model = run(cfg)
    assert summary['jaccard_agents'] == 3
    assert summary['jaccard_pairs'] == 3
    assert summary['jaccard_method'] == 'sampled_agents'
    assert 0 <= summary['mean_jaccard'] <= 1
