"""Reproducible whole-solver timing, after JIT warm-up; exact output comparisons."""
import csv, platform, statistics, time, sys
from pathlib import Path
from src.solver import run
from validation.reference_v31_solver import run as reference
from src.fast_kernel import warmup
import numpy, numba
from main import save
def main():
    with open('data/dataset.csv') as f:
        base={r['parameter']:r['value'] for r in csv.DictReader(f)}
    base.update(trajectory_stride=50,sample_interval=500)
    cases=[
        ('A_single',dict(max_steps=20000)),
        ('B_mask',dict(max_steps=25000,field_size=3,field_pattern='mask',mask=85)),
        ('C_perturb',dict(max_steps=35000,perturb_q=4)),
        ('D_cycle',dict(max_steps=25000,n_ants=2,pair_x=-2,pair_y=-2,pair_d=1,update_mode=1)),
        ('E_20',dict(max_steps=25000,n_ants=20,spawn_size=15,detect_interval=520)),
        ('F_random',dict(max_steps=25000,n_ants=5,spawn_size=4,update_mode=2)),
        ('G_paired',dict(max_steps=25000,n_ants=10,spawn_size=10,independent_control=1)),
        ('E_100',dict(max_steps=16000,n_ants=100,spawn_size=32,detect_interval=520,jaccard_sample_agents=20)),
    ]
    t=time.perf_counter();warmup();print('JIT warmup seconds:',time.perf_counter()-t,flush=True)
    print(platform.platform(),sys.version.split()[0], 'NumPy',numpy.__version__,'Numba',numba.__version__,flush=True)
    reps=int(sys.argv[1]) if len(sys.argv)>1 else 2
    rows=[]
    for name,c in cases:
        results={}; times={}
        for backend in ('v31','numba','auto'):
            times[backend]=[]
            for _ in range(reps):
                t=time.perf_counter()
                s,a,h,m=(reference if backend=='v31' else run)(dict(base,**c,backend=backend))
                times[backend].append(time.perf_counter()-t)
                results[backend]=(s,a,h,m.key(),m.events,m.divergence,m.lag_msd,m.perturbations)
        assert results['v31']==results['numba']==results['auto'],name
        p,n,a=(statistics.median(times[b]) for b in ('v31','numba','auto'))
        row=dict(case=name,agents=c.get('n_ants',1),ticks=c['max_steps'],repetitions=reps,
                 v31_seconds=p,numba_seconds=n,auto_seconds=a,numba_speedup=p/n,auto_speedup=p/a,exact_match=True)
        rows.append(row); print(row,flush=True)
        save('validation/benchmark.csv',rows)
if __name__=='__main__':main()
