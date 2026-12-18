import argparse,csv
from pathlib import Path
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.statistics import wilson

def main():
    p=argparse.ArgumentParser(); p.add_argument('directory'); a=p.parse_args(); root=Path(a.directory)
    with (root/'summary.csv').open() as f: rows=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in rows: groups[int(r['group'])].append(r)
    for key in ('highway_fraction','msd','gyration_radius','interaction_field','scaling_exponent'):
        x=[]; y=[]
        for g,rs in groups.items():
            v=[float(r[key]) for r in rs if r.get(key,'')!='']
            if v: x.append(g); y.append(sum(v)/len(v))
        fig,ax=plt.subplots(); ax.scatter(x,y,s=12); ax.set(xlabel='Case group',ylabel='Mean '+key); fig.tight_layout(); fig.savefig(root/f'aggregate_{key}.png',dpi=150); plt.close(fig)
    out=[]
    for g,rs in groups.items():
        r=[v for v in rs if v.get('recovery_status') and v['recovery_status']!='not_contacted']
        if r:
            count=sum(v['recovery_status']=='restored' for v in r); lo,hi=wilson(count,len(r)); out.append(dict(group=g,contacted=len(r),restored=count,probability=count/len(r),lower=lo,upper=hi))
    if out:
        with (root/'recovery_statistics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
    import numpy as np
    from matplotlib.colors import ListedColormap,BoundaryNorm
    pair=[r for r in rows if r.get('input_pair_x','')!='']
    if pair:
        modes=sorted(set(int(r['update_mode']) for r in pair))
        coords=[int(r['input_pair_x']) for r in pair]+[int(r['input_pair_y']) for r in pair]; low,high=min(coords),max(coords)
        for mode in modes:
            for d in range(4):
                z=np.full((high-low+1,high-low+1),np.nan)
                for r in pair:
                    if int(r['update_mode'])!=mode or int(r['input_pair_d'])!=d: continue
                    x,y=int(r['input_pair_x']),int(r['input_pair_y']); z[y-low,x-low]=0 if r.get('exact_cycle') else 1+round(2*float(r['highway_fraction']))
                fig,ax=plt.subplots(); cm=ListedColormap(['#555555','#dddddd','#e8a55b','#3178bc']); cm.set_bad('white'); im=ax.imshow(z,origin='lower',extent=(low-.5,high+.5,low-.5,high+.5),cmap=cm,norm=BoundaryNorm([-.5,.5,1.5,2.5,3.5],4)); cb=fig.colorbar(im,ticks=range(4)); cb.ax.set_yticklabels(['Exact cycle','No translating','One translating','Two translating']); ax.set(xlabel='x2',ylabel='y2',title=f'Mode {mode}, direction {d}'); fig.tight_layout(); fig.savefig(root/f'map_mode{mode}_dir{d}.png',dpi=150); plt.close(fig)
    # Density curves use actual density, not the requested target.
    density=[r for r in rows if r.get('actual_density','')!='' and r.get('input_target_density','')!='']
    if density:
        for key in ('highway_fraction','interaction_field','polarization','lag_exponent'):
            fig,ax=plt.subplots()
            for n in sorted(set(int(r['n_ants']) for r in density)):
                sub=[r for r in density if int(r['n_ants'])==n]; xs=[]; ys=[]; sd=[]
                for rho in sorted(set(float(r['actual_density']) for r in sub)):
                    v=[float(r[key]) for r in sub if float(r['actual_density'])==rho and r.get(key,'')!='']
                    if v: xs.append(rho); ys.append(np.mean(v)); sd.append(np.std(v,ddof=1) if len(v)>1 else 0)
                if xs: ax.errorbar(xs,ys,yerr=sd,marker='o',label=f'N={n}')
            ax.set(xlabel='Actual initial density',ylabel=key); ax.legend(); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(root/f'density_{key}.png',dpi=150); plt.close(fig)
    cells=[r for r in rows if r.get('input_perturb_cell_x','')!='' and r.get('input_perturb_step')=='15177']
    if cells:
        labels=['not_contacted','preserved_within_horizon','restored','changed','undetected_or_unresolved']; z=np.full((7,7),np.nan)
        for r in cells:
            if r.get('recovery_status') in labels: z[int(r['input_perturb_cell_y'])+3,int(r['input_perturb_cell_x'])+3]=labels.index(r['recovery_status'])
        fig,ax=plt.subplots(); cm=ListedColormap(['#ddd','#9dc6d9','#57a56f','#e1b054','#b95555']); cm.set_bad('white'); im=ax.imshow(z,origin='lower',extent=(-3.5,3.5,-3.5,3.5),cmap=cm,norm=BoundaryNorm(np.arange(-.5,5.5),5)); cb=fig.colorbar(im,ticks=range(5)); cb.ax.set_yticklabels(labels); ax.set(xlabel='Relative x',ylabel='Relative y'); fig.tight_layout(); fig.savefig(root/'perturbation_map.png',dpi=150); plt.close(fig)
    # Compare identical starting configurations in the deterministic pair sweep.
    pairs={}
    for r in pair:
        key=tuple(r['input_pair_'+k] for k in ('x','y','d'))+(r['seed'],)
        pairs.setdefault(key,{})[int(r['update_mode'])]=r
    compare=[]
    for k,v in pairs.items():
        if 0 in v and 1 in v:
            compare.append(dict(x=k[0],y=k[1],direction=k[2],seed=k[3],delta_highway=float(v[1]['highway_fraction'])-float(v[0]['highway_fraction']),delta_msd=float(v[1]['msd'])-float(v[0]['msd']),period_sync=v[0]['exact_cycle'],period_seq=v[1]['exact_cycle']))
    if compare:
        with (root/'paired_update_comparison.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(compare[0])); w.writeheader(); w.writerows(compare)
    stats=[]
    for g,rs in groups.items():
        for key in ('classic_fraction','translated_fraction','highway_fraction','interaction_field','lag_exponent','polarization'):
            v=np.array([float(r[key]) for r in rs if r.get(key,'')!=''])
            if not len(v): continue
            rng=np.random.default_rng(42); lo,hi=(np.quantile(rng.choice(v,(4000,len(v)),replace=True).mean(axis=1),[.025,.975]) if len(v)>=2 else (None,None))
            stats.append(dict(group=g,metric=key,n=len(v),mean=v.mean(),lower=lo,upper=hi))
    if stats:
        with (root/'replicate_statistics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(stats[0])); w.writeheader(); w.writerows(stats)
if __name__=='__main__':main()
