import csv

def make(cfg,rng):
    L=int(cfg['field_size']); p=float(cfg['black_probability']); n=int(cfg['n_ants']); a=L//2
    if L<1 or L%2!=1 or not 0<=p<=1: raise ValueError('field_size must be positive odd; probability in [0,1]')
    cells=[(x,y) for y in range(-a,a+1) for x in range(-a,a+1)]
    pattern=cfg.get('field_pattern','random')
    if pattern=='mask': black={c for i,c in enumerate(cells) if int(cfg['mask'])>>i&1}
    elif pattern=='checker': black={c for c in cells if sum(c)%2==0}
    elif pattern=='cross': black={c for c in cells if 0 in c}
    elif pattern in ('compact','stripes','checker_matched','cross_matched','random_matched'):
        q=int(cfg.get('field_count',round(len(cells)*p)))
        if not 0<=q<=len(cells): raise ValueError('Invalid field_count')
        keys={'compact':lambda c:(max(map(abs,c)),sum(v*v for v in c)), 'stripes':lambda c:(c[0]%2,c[0],c[1]), 'checker_matched':lambda c:(sum(c)%2,max(map(abs,c))), 'cross_matched':lambda c:(min(map(abs,c)),max(map(abs,c)))}
        black=set(rng.sample(cells,q) if pattern=='random_matched' else sorted(cells,key=keys[pattern])[:q])
    elif pattern=='random': black={c for c in cells if rng.random()<p}
    else: raise ValueError('Unknown field pattern')
    if cfg.get('agents_file'):
        with open(cfg['agents_file'],newline='') as f: agents=[(int(r['x']),int(r['y']),'NESW'.index(r['direction'])) for r in csv.DictReader(f)]
    elif cfg.get('pair_x','')!='': agents=[(0,0,0),(int(cfg['pair_x']),int(cfg['pair_y']),int(cfg['pair_d']))]
    elif n==1: agents=[(0,0,int(cfg.get('initial_direction',0)))]
    else:
        L=int(cfg['spawn_size']); pts=rng.sample(range(L*L),n)
        agents=[(i%L,i//L,rng.randrange(4)) for i in pts]
    if any(not 0<=a[2]<4 for a in agents): raise ValueError('Invalid direction')
    if len(agents)!=n: raise ValueError('Agent count mismatch')
    return black,agents
