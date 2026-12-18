"""Balanced, reproducible research design for version 3.1.

The default plan keeps exhaustive coverage where it is scientifically useful,
while reducing horizons/repetitions in the most expensive collective runs.
"""
import itertools
import math


def _budget(cfg, steps, n=None):
    out = dict(cfg)
    n = int(n if n is not None else out.get('n_ants', 1))
    out['max_steps'] = int(steps)
    out.setdefault('sample_interval', 500)
    out.setdefault('trajectory_stride', 50)
    # Detection is less frequent for large collectives to avoid repeatedly
    # scanning long histories for every agent. The underlying movement is unchanged.
    out.setdefault('detect_interval', 520 if n >= 20 else 104)
    # Preserve exact all-agent Jaccard for small groups; use a deterministic
    # 20-agent sample for large groups to bound memory and pairwise work.
    if n > 20:
        out.setdefault('jaccard_sample_agents', 20)
    return out


def legacy_cases(series, pilot=False):
    if pilot:
        reps = 2
        steps = 12000
        if series == 'A':
            from .experiments import cases
            for c in cases('A'):
                yield _budget(c, steps, c.get('n_ants', 1))
            return
        if series == 'B':
            for mask in range(16):
                yield _budget(dict(field_size=3, field_pattern='mask', mask=mask), steps)
            for L, p in itertools.product((5, 11), (.1, .5)):
                yield _budget(dict(field_size=L, black_probability=p, repetitions=reps), steps)
            for pattern in ('compact', 'stripes', 'checker_matched', 'cross_matched', 'random_matched'):
                yield _budget(dict(field_size=11, field_count=40, field_pattern=pattern,
                                   repetitions=reps if pattern == 'random_matched' else 1), steps)
        elif series == 'C':
            for q in (1, 4, 16):
                yield _budget(dict(perturb_q=q, repetitions=reps), 20000)
        elif series == 'D':
            from .experiments import cases
            for c in cases('D', False):
                yield _budget(c, steps, 2)
        elif series == 'E':
            for n, p in itertools.product((5, 10), (.1, .5)):
                yield _budget(dict(n_ants=n, spawn_size=math.ceil(math.sqrt(n/p)),
                                   target_density=p, repetitions=reps), steps, n)
        elif series == 'F':
            for mode in range(3):
                yield _budget(dict(n_ants=5, spawn_size=4, update_mode=mode, repetitions=reps), steps, 5)
            for order_seed in range(3):
                yield _budget(dict(n_ants=5, spawn_size=4, update_mode=2, seed=42,
                                   update_seed=10000+order_seed, study='fixed_geometry'), steps, 5)
        elif series == 'G':
            for n, p in ((5, .1), (5, .5), (10, .1), (10, .5)):
                yield _budget(dict(n_ants=n, spawn_size=math.ceil(math.sqrt(n/p)),
                                   target_density=p, independent_control=1, repetitions=reps), steps, n)
        else:
            raise ValueError(series)
        return

    if series == 'A':
        from .experiments import cases
        for c in cases('A'):
            yield _budget(c, int(c.get('max_steps', 20000)), c.get('n_ants', 1))

    elif series == 'B':
        # Exhaustive 3x3 binary fields; 20k is sufficient for a screening horizon.
        for mask in range(512):
            yield _budget(dict(field_size=3, field_pattern='mask', mask=mask), 20000)
        # Replicated random fields at three spatial scales.
        for L, p in itertools.product((5, 11, 21), (.1, .5)):
            yield _budget(dict(field_size=L, black_probability=p, repetitions=30), 50000)
        # Equal black-cell count, different spatial organization.
        for pattern in ('compact', 'stripes', 'checker_matched', 'cross_matched', 'random_matched'):
            yield _budget(dict(field_size=11, field_count=40, field_pattern=pattern,
                               repetitions=30 if pattern == 'random_matched' else 1), 50000)

    elif series == 'C':
        for q in (1, 2, 4, 8, 16, 32):
            yield _budget(dict(perturb_q=q, repetitions=30), 65000)
        # Fine spatial map around the expected impact point.
        for x, y in itertools.product(range(-3, 4), repeat=2):
            yield _budget(dict(perturb_q=1, perturb_step=15177, perturb_cell_x=x,
                               perturb_cell_y=y, study='cell_map'), 65177)
        # Full phase scan over the 104-step classical highway period.
        for phase in range(104):
            yield _budget(dict(perturb_q=1, perturb_step=15177+phase, perturb_cell_x=0,
                               perturb_cell_y=0, study='phase', phase=phase), 65177+phase)

    elif series == 'D':
        # Mixed-resolution map: unit spacing near the interaction region and
        # spacing 2 in the outer region. Even-parity starts are tested in both
        # deterministic update modes; odd-parity starts only need synchronous mode.
        points = set(itertools.product(range(-4, 5), repeat=2))
        outer = set(itertools.product(range(-10, 11, 2), repeat=2)) - set(
            itertools.product(range(-4, 5, 2), repeat=2))
        points.update(outer)
        for x, y in sorted(points):
            modes = (0, 1) if (x+y) % 2 == 0 else (0,)
            for d in range(4):
                for mode in modes:
                    yield _budget(dict(n_ants=2, pair_x=x, pair_y=y, pair_d=d,
                                       update_mode=mode), 40000, 2)

    elif series == 'E':
        # 30 repeats for N<=20, 15 for N=50 and 5 for N=100.
        # The largest groups are retained as stress tests, not overclaimed as
        # high-precision probability estimates.
        for n, p in itertools.product((2, 5, 10, 20, 50, 100), (.05, .1, .5, 1.0)):
            r = 30 if n <= 20 else 15 if n == 50 else 5
            cfg = dict(n_ants=n, spawn_size=math.ceil(math.sqrt(n/p)),
                       target_density=p, repetitions=r)
            yield _budget(cfg, 50000, n)

    elif series == 'F':
        for mode in range(3):
            yield _budget(dict(n_ants=5, spawn_size=4, update_mode=mode, repetitions=30), 50000, 5)
        # Same starting geometry, different random update permutations.
        for order_seed in range(30):
            yield _budget(dict(n_ants=5, spawn_size=4, update_mode=2, seed=42,
                               update_seed=10000+order_seed, study='fixed_geometry'), 50000, 5)

    elif series == 'G':
        for n, p in ((5, .1), (5, .5), (10, .1), (10, .5)):
            yield _budget(dict(n_ants=n, spawn_size=math.ceil(math.sqrt(n/p)),
                               target_density=p, independent_control=1, repetitions=25), 50000, n)

    else:
        raise ValueError(series)


PROFILES = ('fast', 'standard', 'full')

def research_cases(series, profile='standard'):
    """Reduced, fixed-seed designs. FULL reproduces V3.1's research plan."""
    import random
    if profile not in PROFILES:
        raise ValueError(profile)
    if profile == 'full':
        yield from legacy_cases(series)
        return
    fast = profile == 'fast'
    K = 16000 if fast else 25000
    r = 2 if fast else 6
    def budget(c, steps=K):
        return _budget(c, steps)
    if series == 'A':
        yield from legacy_cases('A')
    elif series == 'B':
        # Stratify masks by number of black cells, retaining both extremes.
        # Fixed sampling seed is independent of the model seed.
        rng = random.Random(3201)
        for q in range(10):
            masks = [m for m in range(512) if bin(m).count('1') == q]
            for m in sorted(rng.sample(masks, min(len(masks), 1 if fast else 6))):
                yield budget(dict(field_size=3, field_pattern='mask', mask=m))
        for L,p in itertools.product((5,11) if fast else (5,11,21),(.1,.5)):
            yield budget(dict(field_size=L,black_probability=p,repetitions=r))
        for pattern in ('compact','stripes','checker_matched','cross_matched','random_matched'):
            yield budget(dict(field_size=11,field_count=40,field_pattern=pattern,
                              repetitions=r if pattern=='random_matched' else 1))
    elif series == 'C':
        horizon = 23000 if fast else 35000
        for q in (1,4,16) if fast else (1,2,4,8,16,32):
            yield budget(dict(perturb_q=q,repetitions=r),horizon)
        for x,y in itertools.product((-3,0,3) if not fast else (0,),repeat=2):
            yield budget(dict(perturb_q=1,perturb_step=15177,perturb_cell_x=x,
                              perturb_cell_y=y,study='cell_map'),horizon)
        for phase in range(0,104,26 if fast else 13):
            yield budget(dict(perturb_q=1,perturb_step=15177+phase,perturb_cell_x=0,
                              perturb_cell_y=0,study='phase',phase=phase),horizon+phase)
    elif series == 'D':
        # Dense core, selected farther offsets plus known long exact cycles.
        points={(0,0),(-2,-1),(-2,2),(-2,-2),(1,0)}
        if not fast:
            points.update(itertools.product(range(-1,2),repeat=2))
            points.update({(2,0),(0,2),(-2,0),(0,-2),(4,4),(4,0),(0,4)})
        for x,y in sorted(points):
            for d in range(4):
                for mode in ((0,1) if (x+y)%2==0 else (0,)):
                    yield budget(dict(n_ants=2,pair_x=x,pair_y=y,pair_d=d,update_mode=mode))
    elif series == 'E':
        for n,p in itertools.product((2,5,10) if fast else (2,5,10,20),(.1,.5) if fast else (.05,.1,.5)):
            yield budget(dict(n_ants=n,spawn_size=math.ceil(math.sqrt(n/p)),
                              target_density=p,repetitions=r))
        if not fast:
            for n in (50,100):
                yield budget(dict(n_ants=n,spawn_size=math.ceil(math.sqrt(n/.1)),
                                  target_density=.1,repetitions=1),16000)
    elif series == 'F':
        for mode in range(3):
            yield budget(dict(n_ants=5,spawn_size=4,update_mode=mode,repetitions=r))
        for order_seed in range(3 if fast else 8):
            yield budget(dict(n_ants=5,spawn_size=4,update_mode=2,seed=42,
                              update_seed=10000+order_seed,study='fixed_geometry'))
    elif series == 'G':
        for n,p in ((5,.1),(5,.5),(10,.1),(10,.5)):
            yield budget(dict(n_ants=n,spawn_size=math.ceil(math.sqrt(n/p)),
                              target_density=p,independent_control=1,repetitions=r))
    else:
        raise ValueError(series)

def work_units(cfg):
    """Count shared and paired-control agent updates (not CPU instructions)."""
    k,n=int(cfg['max_steps']),int(cfg['n_ants'])
    extra=k*n if int(cfg.get('independent_control',0)) else 0
    if int(cfg.get('perturb_q',0)):
        extra+=max(0,k-int(cfg.get('perturb_step',15000)))
    return k*n+extra
