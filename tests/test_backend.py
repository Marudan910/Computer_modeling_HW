import csv
import random
from pathlib import Path
import pytest
from src.solver import run
from src.fast_kernel import FastState
from src.model import Model

def base():
    with open('data/dataset.csv') as f:
        return {r['parameter']:r['value'] for r in csv.DictReader(f)}

CASES=[
    dict(max_steps=10497),
    dict(max_steps=16000),
    dict(n_ants=2,agents_file='data/overlap_2.csv',max_steps=1400),
    dict(n_ants=3,agents_file='data/overlap_3.csv',max_steps=1400),
    dict(n_ants=2,pair_x=-2,pair_y=-2,pair_d=1,update_mode=1,max_steps=2500),
    dict(n_ants=5,spawn_size=4,update_mode=2,update_seed=891,max_steps=4000),
    dict(n_ants=5,spawn_size=4,update_mode=2,max_steps=4000),
    dict(n_ants=5,spawn_size=4,update_mode=0,independent_control=1,max_steps=12000),
    dict(n_ants=7,spawn_size=4,black_probability=.4,jaccard_sample_agents=3,max_steps=3500),
    dict(max_steps=19000,perturb_q=4,perturb_step=15000),
]
@pytest.mark.parametrize('override',CASES)
def test_complete_result(override):
    c=dict(base(),**override)
    s,a,h,m=run(dict(c,backend='python'))
    S,A,H,M=run(dict(c,backend='numba'))
    assert (s,a,h)==(S,A,H)
    assert m.key()==M.key()
    for attr in ('lag_msd','divergence','perturbations','events'):
        assert getattr(m,attr)==getattr(M,attr)

@pytest.mark.parametrize('mode',[0,1,2])
def test_tick_by_tick(mode):
    field={(-3,4),(0,0),(2,-2)}
    agents=[(0,0,0),(0,0,1),(-3,4,3),(2,-2,2)]
    model=Model(field.copy(),agents.copy(),mode)
    a=FastState(field,agents,500,[])
    r1=random.Random(42);r2=random.Random(42)
    for count in (1,17,256,31):
        states,colors,_=a.advance(count,mode,r1)
        for state,cc in zip(states,colors):
            c,_=model.step(r2)
            assert c==cc
            assert model.agents==list(map(tuple,state))
    assert r1.getstate()==r2.getstate()

def test_explicit_perturbations(tmp_path):
    p=tmp_path/'flips.csv'
    p.write_text('step,x,y\n0,0,0\n256,1,1\n257,0,0\n1000,-2,-2\n')
    c=dict(base(),max_steps=2000,n_ants=4,spawn_size=3,update_mode=2,perturbations_file=str(p))
    s,a,h,m=run(dict(c,backend='python'))
    S,A,H,M=run(dict(c,backend='numba'))
    assert (s,a,h,m.key())==(S,A,H,M.key())

def test_profiles():
    from src.research import research_cases
    for p in ('fast','standard','full'):
        for s in 'ABCDEFG':
            cases=list(research_cases(s,p))
            assert cases
            if s=='C':
                assert all(c['max_steps']>c.get('perturb_step',15000) for c in cases)
