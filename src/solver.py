import csv,random,math
from collections import Counter,deque
from .model import Model,flip
from .initial_conditions import make
from .highway import Detector
from .metrics import metrics
from .cycles import ExactCycle
from .statistics import lag_msd, fit_scaling

def _coord_key(x, y):
    """Injective compact integer key for an arbitrary signed grid coordinate."""
    a = 2*x if x >= 0 else -2*x-1
    b = 2*y if y >= 0 else -2*y-1
    z = a + b
    return z*(z+1)//2 + b

def run(cfg):
    seed=int(cfg['seed']); rng=random.Random(seed); field,agents=make(cfg,rng)
    field_initial=field.copy()
    update_rng=random.Random(int(cfg['update_seed'])) if cfg.get('update_seed','')!='' else rng
    model=Model(field,agents,int(cfg['update_mode'])); initial=agents.copy(); n=len(agents)
    K=int(cfg['max_steps']); interval=int(cfg['sample_interval']); tau=int(cfg['velocity_window'])
    if min(n,K,interval,tau)<1 or model.mode not in (0,1,2): raise ValueError('Invalid configuration')
    detectors=[Detector(int(cfg['max_period']),int(cfg['confirm_periods']),int(cfg['detect_interval']),int(cfg.get('min_observation',1040))) for _ in agents]
    if any(d.repeats<2 or d.interval<1 or d.max_period<2 for d in detectors): raise ValueError('Invalid detector settings')
    control_enabled=int(cfg.get('independent_control',0)) != 0
    controls=[Model(field.copy(),[a],0) for a in initial] if control_enabled else []
    control_detectors=[Detector(int(cfg['max_period']),int(cfg['confirm_periods']),int(cfg['detect_interval']),int(cfg.get('min_observation',1040))) for _ in controls]
    # Keep personal trails as packed integer coordinates rather than Python (x, y) tuples.
    # For large collectives, sample a bounded number of agents for pairwise Jaccard statistics.
    visited=set(); own=[set() for _ in agents]; history=[]; positions=deque([initial],maxlen=tau+1)
    jaccard_enabled = int(cfg.get('compute_jaccard', 1)) != 0 and n > 1
    jaccard_limit = int(cfg.get('jaccard_sample_agents', 0))
    if jaccard_enabled:
        if jaccard_limit > 1 and n > jaccard_limit:
            jaccard_indices = sorted({round(i*(n-1)/(jaccard_limit-1)) for i in range(jaccard_limit)})
        else:
            jaccard_indices = list(range(n))
        jaccard_slots = {agent: slot for slot, agent in enumerate(jaccard_indices)}
        visits = [set() for _ in jaccard_indices]
    else:
        jaccard_indices = []; jaccard_slots = {}; visits = []
    meetings=interactions=0; perturb={}; exact=None; cycle=ExactCycle(model) if model.mode!=2 else None; first_highway=[None]*n
    trajectory=[initial.copy()]; stride=int(cfg.get("trajectory_stride",10)); local_checks=[None]*n; local_radius=int(cfg.get("local_radius",8))
    if stride<1 or local_radius<0: raise ValueError("Invalid trajectory/local settings")
    if cfg.get('perturbations_file'):
        with open(cfg['perturbations_file'],newline='') as f:
            for r in csv.DictReader(f): perturb.setdefault(int(r['step']),set()).add((int(r['x']),int(r['y'])))
    q=int(cfg.get('perturb_q',0)); kp=int(cfg.get('perturb_step',15000)); impact_cells=set(); first_contact=None; baseline=None; baseline_model=None; divergence=[]; first_recovery=None; first_deviation=None
    if controls and (q or perturb): raise ValueError('Independent control requires no external perturbations')
    if q and (n!=1 or model.mode==2 or not 0<=kp<K): raise ValueError('Automatic perturbation requires one deterministic agent and 0 <= perturb_step < max_steps')
    if q<0 or int(cfg.get('perturb_radius',3))<0 or q>(2*int(cfg.get('perturb_radius',3))+1)**2: raise ValueError('Invalid perturbation size')
    if q and cfg.get('perturbations_file'): raise ValueError('Use either automatic or explicit perturbations')
    if any(not 0<=t<K for t in perturb): raise ValueError('Perturbation tick outside run')
    backend=cfg.get('backend','auto')
    if backend not in ('python','numba','auto'): raise ValueError('Unknown backend')
    fast=None
    if (backend=='numba' or (backend=='auto' and n<=2)) and len(jaccard_indices)<=64:
        from .fast_kernel import FastState
        fast=FastState(field,initial,K,jaccard_indices)
    batch_start=batch_end=0
    seen_count=0
    boundaries=sorted(set(perturb) | ({kp} if q else set()) | {K})
    def sample(k):
        row=metrics(model.agents,initial,positions[0],len(positions)-1)
        row.update(step=k,black_cells=len(model.black),visited_cells=seen_count if fast is not None else len(visited),collision_count=meetings,interaction_field=interactions/(n*k) if k else 0)
        reports_now=[d.report() for d in detectors]
        if exact is not None:
            for r in reports_now: r['regime']='exact_cycle'
        for name,reg in [('classic_fraction','classic'),('translated_fraction','translated_periodic'),('cycle_fraction','local_cycle'),('exact_fraction','exact_cycle'),('undetected_fraction','undetected')]:
            row[name]=sum(r['regime']==reg for r in reports_now)/n
        row['highway_fraction']=row['classic_fraction']+row['translated_fraction']
        row['intermittent_fraction']=sum(d.interruptions>0 for d in detectors)/n
        if controls:
            hc=sum(d.report()['regime'] in ('classic','translated_periodic') for d in control_detectors)/n
            row.update(independent_highway_fraction=hc,delta_highway=row['highway_fraction']-hc,interaction_distance=math.sqrt(sum((a[0]-b.agents[0][0])**2+(a[1]-b.agents[0][1])**2 for a,b in zip(model.agents,controls))/n))
        history.append(row)
    sample(0)
    for k in range(K):
        if q and k==kp:
            a=detectors[0].report()
            if a['regime'] not in ('classic','translated_periodic'): raise ValueError('No detected highway at perturbation step')
            baseline=a; baseline_model=Model(model.black.copy(),model.agents.copy(),model.mode); dx,dy=a['dx'],a['dy']; norm=math.hypot(dx,dy); x,y,_=model.agents[0]
            l=float(cfg.get('perturb_l',10)); h=float(cfg.get('perturb_h',0)); R=int(cfg.get('perturb_radius',3))
            cx=round(x+(l*dx-h*dy)/norm); cy=round(y+(l*dy+h*dx)/norm)
            if cfg.get('perturb_cell_x','')!='':
                u,v=int(cfg['perturb_cell_x']),int(cfg['perturb_cell_y'])
                if q!=1 or max(abs(u),abs(v))>R: raise ValueError('Invalid single-cell offset')
                perturb.setdefault(k,set()).add((cx+u,cy+v))
            else: perturb.setdefault(k,set()).update(rng.sample([(cx+i,cy+j) for i in range(-R,R+1) for j in range(-R,R+1)],q))
        if k in perturb:
            for p in perturb[k]: flip(model.black,p); flip(field_initial,p)
            if fast is not None: fast.perturb(perturb[k])
            impact_cells.update(perturb[k]); exact=None; cycle=ExactCycle(model,k) if model.mode!=2 else None; local_checks=[None]*n
            for d in detectors: d.reset(k)
        old=model.agents
        if fast is None:
            counts=Counter(a[:2] for a in old)
            if first_contact is None and impact_cells and impact_cells.intersection(counts): first_contact=k
            meetings+=sum(c*(c-1)//2 for c in counts.values())
            old=old.copy()
            colors,order=model.step(update_rng)
        else:
            if k==batch_end:
                batch_start=k
                batch_end=min(k+256,next(t for t in boundaries if t>k))
                states,all_colors,totals=fast.advance(batch_end-k,model.mode,update_rng)
            idx=k-batch_start
            colors=all_colors[idx]
            model.agents=[tuple(a) for a in states[idx]]
            contacts,interaction,seen_count=totals[idx]
            meetings+=contacts; interactions+=interaction
            if first_contact is None and impact_cells and any(a[:2] in impact_cells for a in old): first_contact=k
            # Replay flips only for exact-cycle and local-patch checks; the
            # compiled field is authoritative for movement and parity metrics.
            for a in old: flip(model.black,a[:2])
            order=range(n)
        for control,detector in zip(controls,control_detectors):
            prev=control.agents[0]; cc,_=control.step(); detector.add(k+1,prev,cc[0],control.agents[0])
        if baseline_model is not None:
            if model.mode==2: raise ValueError("Automatic paired perturbation requires deterministic mode")
            baseline_model.step()
            if first_deviation is None and model.agents!=baseline_model.agents: first_deviation=k+1
            if (k+1)%interval==0 or k+1==K:
                divergence.append(dict(step=k+1,field_difference=len(model.black ^ baseline_model.black),agent_difference=math.sqrt(sum((a[0]-b[0])**2+(a[1]-b[1])**2 for a,b in zip(model.agents,baseline_model.agents))/n)))
        for i in order:
            if fast is None:
                p=old[i][:2]
                # Total parity from current history, with synchronous reads reconstructed below.
                key = _coord_key(*p)
                own_before = key in own[i]
                interactions += colors[i] ^ int(p in field_initial) ^ int(own_before)
                visited.add(key)
                slot = jaccard_slots.get(i)
                if slot is not None:
                    visits[slot].add(key)
                if own_before:
                    own[i].remove(key)
                else:
                    own[i].add(key)
            detectors[i].add(k+1,old[i],colors[i],model.agents[i])
            a=detectors[i].active
            if first_highway[i] is None and a and (a['dx'] or a['dy']): first_highway[i]=a['detected']
        positions.append(model.agents.copy())
        if (k+1)%stride==0: trajectory.append(model.agents.copy())
        # Optional same-phase local field comparison after discovery. A mismatch is
        # recorded independently: distant wake or other agents can change the patch.
        for i,d in enumerate(detectors):
            a=d.active
            if a is None: local_checks[i]=None; continue
            if (k+1-a['detected'])%a['period']==0 and (local_checks[i] is None or local_checks[i][0]!=a['detected'] or local_checks[i][3]<10):
                x,y,_=model.agents[i]
                patch=frozenset((u,v) for u in range(-local_radius,local_radius+1) for v in range(-local_radius,local_radius+1) if (x+u,y+v) in model.black)
                prev=local_checks[i]
                if prev is None or prev[0]!=a['detected']: local_checks[i]=(a['detected'],patch,0,0)
                else: local_checks[i]=(prev[0],patch,prev[2]+int(patch==prev[1]),prev[3]+1)
        if baseline and first_deviation is not None and first_recovery is None:
            r=detectors[0].report()
            if r["regime"] in ("classic","translated_periodic") and r["start"]>=first_deviation: first_recovery=r.copy()
        if cycle is not None and exact is None: exact=cycle.add(model)
        if (k+1)%interval==0 or k+1==K: sample(k+1)
    reports=[dict(agent=i+1,x=a[0],y=a[1],direction='NESW'[a[2]],first_highway=first_highway[i],interruptions=d.interruptions,**d.report()) for i,(a,d) in enumerate(zip(model.agents,detectors))]
    for i,r in enumerate(reports):
        if controls:
            c=control_detectors[i].report(); r.update({f'independent_{key}':val for key,val in c.items()})
        check=local_checks[i]; r['local_matches']=check[2] if check else 0; r['local_comparisons']=check[3] if check else 0
        if exact is not None:
            r.update(regime='exact_cycle',period=exact,dx=0,dy=0,start=cycle.origin,detected=cycle.origin+exact)
    summary=dict(history[-1],seed=seed,n_ants=n,update_mode=model.mode,exact_cycle=exact,first_contact=first_contact)
    summary['external_disruptions']=int(first_deviation is not None)
    summary['internal_disruptions']=sum(d.interruptions for d in detectors)
    summary['first_highway_start']=min((e['start'] for d in detectors for e in d.events+([d.active] if d.active else []) if e['dx'] or e['dy']),default=None)
    summary['first_highway']=first_highway[0] if n==1 else None
    summary['recovery_time']=None; summary['recovery_status']=None; summary['first_deviation']=first_deviation
    if baseline:
        r=first_recovery or reports[0]
        if first_contact is None: summary['recovery_status']='not_contacted'
        elif first_deviation is None: summary['recovery_status']='preserved_within_horizon'
        elif r['regime'] in ('classic','translated_periodic') and r['start']>=first_deviation:
            summary['recovery_detected']=r['detected']-kp
            summary['recovery_time']=r['start']-kp
            summary['recovery_after_deviation']=r['start']-first_deviation
            summary['recovery_status']='restored' if (r['period'],r['dx'],r['dy'])==(baseline['period'],baseline['dx'],baseline['dy']) else 'changed'
        else: summary['recovery_status']='undetected_or_unresolved'
    for row in history:
        row.update(visited_efficiency=row["visited_cells"]/(n*row["step"]) if row["step"] else None)
    summary["visited_efficiency"]=history[-1]["visited_efficiency"]
    summary["actual_density"]=n/int(cfg["spawn_size"])**2 if n>1 and not cfg.get("agents_file") and cfg.get("pair_x", "")=="" else None
    if fast is not None: visits=fast.visits(jaccard_indices)
    if len(visits) >= 2:
        jaccard_values = []
        for i,a in enumerate(visits):
            for b in visits[i+1:]:
                common=len(a & b)
                union=len(a)+len(b)-common
                jaccard_values.append(common/union if union else 1.0)
        summary['mean_jaccard'] = sum(jaccard_values)/len(jaccard_values) if jaccard_values else None
        summary['jaccard_agents'] = len(visits)
        summary['jaccard_pairs'] = len(jaccard_values)
        summary['jaccard_method'] = 'sampled_agents' if len(visits) < n else 'all_pairs'
    else:
        summary['mean_jaccard'] = None
        summary['jaccard_agents'] = len(visits)
        summary['jaccard_pairs'] = 0
        summary['jaccard_method'] = 'disabled'
    model.lag_msd=lag_msd(trajectory,stride)
    summary.update(fit_scaling(model.lag_msd))
    # Exact same-phase scaling for a sustained translating segment.
    for i,r in enumerate(reports):
        r['phase_exponent_theoretical']=2.0 if r['regime'] in ('classic','translated_periodic') else None
        r['local_status']='consistent' if r['local_comparisons'] and r['local_matches']==r['local_comparisons'] else 'mismatch' if r['local_comparisons'] else 'not_checked'
    summary['phase_exponent_theoretical']=2.0 if all(r['phase_exponent_theoretical']==2 for r in reports) else None
    summary['group_regime']='exact_cycle' if exact else 'all_translating' if summary['highway_fraction']==1 else 'mixed' if summary['highway_fraction']>0 else 'local_cycles' if summary['cycle_fraction']==1 else 'undetected_or_mixed_cycles'
    # Observational labels; exact-cycle proof takes precedence. Do not equate parallel motion with binding.
    summary['directional_order']='undefined' if summary['polarization'] is None else 'aligned' if summary['polarization']>=.9 else 'opposed_or_dispersed' if summary['polarization']<=.25 else 'partial'
    summary['local_consistent_fraction']=sum(r['local_status']=='consistent' for r in reports)/n
    summary['all_translating_same_velocity']=bool(summary['highway_fraction']==1 and len({(r['dx']/r['period'],r['dy']/r['period']) for r in reports})==1)
    summary['collision_fraction']=2*meetings/(n*(n-1)*K) if n>1 else None
    summary['cycle_search']='not_applicable_random' if cycle is None else 'proved' if exact else 'not_detected_within_budget'
    summary['exact_cycle_epoch']=cycle.origin if exact else None
    summary['exact_cycle_detected']=cycle.origin+exact if exact else None
    model.backend_used='numba' if fast is not None else 'python'
    model.divergence=divergence
    model.perturbations=perturb
    model.events=[d.events+([dict(d.active,end=K)] if d.active else []) for d in detectors]
    return summary,reports,history,model
