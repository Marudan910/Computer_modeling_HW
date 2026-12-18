"""Cross-series tables and figures; only completed observed results are used."""
import csv, sys
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.statistics import wilson
from main import save

def read(root,series):
    p=root/series/'summary.csv'
    return list(csv.DictReader(p.open(encoding='utf-8'))) if p.exists() else []

def figure(root,name,x,y,xlabel,ylabel):
    fig,ax=plt.subplots(); ax.scatter(x,y); ax.set(xlabel=xlabel,ylabel=ylabel); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(root/(name+'.png'),dpi=160); plt.close(fig)

def report(root):
    rows={s:read(root,s) for s in 'ABCDEFG'}
    from src.research import work_units
    counts=[]
    for s,rs in rows.items():
        primary=sum(int(r['n_ants'])*int(r['step']) for r in rs)
        total=sum(work_units(dict(max_steps=r['step'],n_ants=r['n_ants'],
                  independent_control=r.get('input_independent_control') or 0,
                  perturb_q=r.get('input_perturb_q') or 0,
                  perturb_step=r.get('input_perturb_step') or 15000)) for r in rs)
        counts.append(dict(series=s,runs=len(rs),agent_runs=sum(int(r['n_ants']) for r in rs),
                           agent_actions=primary,control_actions=total-primary,total_agent_actions=total))
    save(root/'research_summary.csv',counts)
    b=[r for r in rows['B'] if r.get('input_field_pattern')=='mask']; figure(root,'B_mask_start',[int(r['input_mask']) for r in b if r.get('first_highway_start')],[float(r['first_highway_start']) for r in b if r.get('first_highway_start')],'Mask','Observed onset (ticks)')
    save(root/'B_undetected.csv',[r for r in rows['B'] if not r.get('first_highway')])
    c=defaultdict(list)
    for r in rows['C']:
        if not r.get('input_study'): c[int(r['input_perturb_q'])].append(r)
    outcomes=[]
    for q,rs in sorted(c.items()):
        for status in ('restored','changed','not_contacted','preserved_within_horizon','undetected_or_unresolved'):
            count=sum(r['recovery_status']==status for r in rs); lo,hi=wilson(count,len(rs)); outcomes.append(dict(q=q,status=status,n=len(rs),count=count,probability=count/len(rs),lower=lo,upper=hi))
    save(root/'C_outcomes.csv',outcomes)
    if c:
        fig,ax=plt.subplots()
        for status in sorted({r['status'] for r in outcomes}):
            v=[r for r in outcomes if r['status']==status]; ax.plot([r['q'] for r in v],[r['probability'] for r in v],marker='o',label=status)
        ax.legend(fontsize=7); ax.set(xlabel='Flipped cells',ylabel='Observed probability',ylim=(0,1)); fig.tight_layout(); fig.savefig(root/'C_outcomes.png',dpi=160); plt.close(fig)
    phase=[r for r in rows['C'] if r.get('input_study')=='phase']; save(root/'C_phase.csv',phase)
    d=Counter(int(r['exact_cycle']) for r in rows['D'] if r.get('exact_cycle')); save(root/'D_periods.csv',[dict(period=p,count=n) for p,n in sorted(d.items())])
    if d: figure(root,'D_periods',list(d),list(d.values()),'Exact period','Count')
    e=rows['E']; figure(root,'E_interaction',[float(r['interaction_field']) for r in e],[float(r['highway_fraction']) for r in e],'Field interaction','Translating fraction')
    f=defaultdict(dict)
    for r in rows['F']:
        if r.get('input_study')!='fixed_geometry': f[r['seed']][r['update_mode']]=r
    save(root/'F_fixed_geometry.csv',[r for r in rows['F'] if r.get('input_study')=='fixed_geometry'])
    save(root/'F_paired.csv',[dict(seed=seed,mode=mode,delta_msd=float(r['msd'])-float(v['0']['msd']),delta_highway=float(r['highway_fraction'])-float(v['0']['highway_fraction'])) for seed,v in f.items() if '0' in v for mode,r in v.items() if mode!='0'])
    g=rows['G']; figure(root,'G_shared_vs_independent',[float(r['independent_highway_fraction']) for r in g],[float(r['highway_fraction']) for r in g],'Independent translating fraction','Shared translating fraction')
    gg=defaultdict(list)
    for r in g: gg[(r['n_ants'],r['actual_density'])].append(float(r['delta_highway']))
    stats=[]; rng=np.random.default_rng(42)
    for (n,rho),v in gg.items():
        a=np.array(v); lo,hi=np.quantile(rng.choice(a,(4000,len(a)),replace=True).mean(axis=1),[.025,.975]) if len(a)>1 else (None,None)
        stats.append(dict(n_ants=n,density=rho,n=len(a),mean_delta=a.mean(),lower=lo,upper=hi))
    save(root/'G_paired_statistics.csv',stats)

if __name__=='__main__': report(Path(sys.argv[1]))
