import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.solver import run
from src.experiments import cases, read_cases
from src.statistics import exponent, wilson, kaplan_meier
from src.visualization import plot_run
from src.research import work_units


def save(path, rows):
    path = Path(path)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def execute(job):
    group, j, c, root, plots = job
    start = time.perf_counter()
    summary, agents, history, model = run(c)
    elapsed = time.perf_counter() - start
    summary.update(group=group, replicate=j, elapsed_seconds=elapsed,
                   scaling_exponent=exponent(history),backend_used=model.backend_used)
    summary.update({f'input_{k}': v for k, v in c.items()})
    if j == 0:
        dest = Path(root) / f'case_{group:04d}'
        dest.mkdir(parents=True, exist_ok=True)
        save(dest / 'history.csv', history)
        save(dest / 'lag_msd.csv', model.lag_msd)
        (dest / 'config.json').write_text(json.dumps(c, indent=2), encoding='utf-8')
        save(dest / 'divergence.csv', model.divergence)
        save(dest / 'applied_perturbations.csv',
             [dict(step=k, x=x, y=y) for k, ps in model.perturbations.items() for x, y in sorted(ps)])
        save(dest / 'period_events.csv',
             [dict(agent=i+1, **{k: v for k, v in e.items() if k != 'word'})
              for i, es in enumerate(model.events) for e in es])
        if plots:
            plot_run(history, model, dest)
    return summary, [dict(group=group, replicate=j, **r) for r in agents]


def _signature(cfg):
    cfg = dict(cfg)
    for name in ('agents_file','perturbations_file'):
        if cfg.get(name):
            cfg[name+'_sha256']=hashlib.sha256(Path(cfg[name]).read_bytes()).hexdigest()
    raw = json.dumps({'version':'3.2','config':cfg}, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


def _write_checkpoint(path, signature, summary, agents):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(signature=signature, summary=summary, agents=agents),
                              ensure_ascii=False, allow_nan=True), encoding='utf-8')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='data/dataset.csv')
    p.add_argument('--series', choices=list('ABCDEFG'))
    p.add_argument('--research', action='store_true')
    p.add_argument('--pilot', action='store_true', help='Legacy alias for --profile fast')
    p.add_argument('--profile', type=str.lower, choices=['fast','standard','full'], default='standard')
    p.add_argument('--backend',choices=['auto','numba','python'],default='auto')
    p.add_argument('--plan',action='store_true',help='Print work budget without running')
    p.add_argument('--design', action='store_true', help='Compatibility flag: series use the selected profile')
    p.add_argument('--legacy-series',action='store_true',help='Use the older V2 single-series designs')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--experiments')
    p.add_argument('--full', action='store_true')
    p.add_argument('--steps', type=int)
    p.add_argument('--output', default='results/run')
    p.add_argument('--no-plots', action='store_true')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--repetitions', type=int)
    args = p.parse_args()
    if args.workers < 1 or (args.repetitions is not None and args.repetitions < 1) or (args.steps is not None and args.steps < 1):
        p.error('Positive workers/repetitions/steps required')

    with open(args.config, newline='', encoding='utf-8-sig') as f:
        base = {r['parameter']: r['value'] for r in csv.DictReader(f)}

    if args.pilot: args.profile='fast'
    if args.full and not args.legacy_series: args.profile='full'
    base['backend']=args.backend
    if args.plan:
        from research_runner import print_plan
        return print_plan(args,base)
    if args.research:
        from research_runner import run_research
        return run_research(args, base)

    if args.series and (args.series == 'G' or not args.legacy_series):
        from src.research import research_cases
        overrides = list(research_cases(args.series, args.profile))
    else:
        overrides = list(cases(args.series, args.full) if args.series
                         else read_cases(args.experiments) if args.experiments else [dict()])

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out / '_checkpoints'
    if not args.resume:
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    allrows, agentrows = [], []
    pending = []
    total_jobs = 0
    for group, override in enumerate(overrides, 1):
        cfg = dict(base, **override)
        cfg['max_steps'] = args.steps or cfg['max_steps']
        reps = args.repetitions if args.repetitions is not None and int(override.get('repetitions', 1)) > 1 else int(override.get('repetitions', 1))
        for j in range(reps):
            job_cfg = dict(cfg, seed=int(cfg['seed']) + j)
            signature = _signature(job_cfg)
            ckpt = checkpoint_dir / f'g{group:04d}_r{j:04d}.json'
            total_jobs += 1
            if args.resume and ckpt.exists():
                try:
                    data = json.loads(ckpt.read_text(encoding='utf-8'))
                    if data.get('signature') == signature:
                        allrows.append(data['summary'])
                        agentrows.extend(data.get('agents', []))
                        work = work_units(job_cfg)
                        print('@@PROGRESS@@' + json.dumps(dict(group=group, replicate=j+1,
                              work_units=work, cached=True)), flush=True)
                        continue
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            pending.append((group, j, job_cfg, str(out), not args.no_plots, ckpt, signature))

    print(f'[{args.series or "custom"}] jobs={total_jobs}, pending={len(pending)}, workers={args.workers}', flush=True)
    if pending and (args.backend=='numba' or (args.backend=='auto' and any(int(j[2]['n_ants'])<=2 for j in pending))):
        from src.fast_kernel import warmup
        warmup()  # compile/cache before spawning workers
    chunk = max(1, args.workers * 2)
    last_save=time.monotonic()
    pool = ProcessPoolExecutor(max_workers=args.workers) if args.workers > 1 else None
    completed_new = 0
    try:
        for start in range(0, len(pending), chunk):
            batch = pending[start:start+chunk]
            if pool:
                futures = {pool.submit(execute, job[:5]): job for job in batch}
                iterator = as_completed(futures)
                for future in iterator:
                    job = futures[future]
                    summary, agents = future.result()
                    _write_checkpoint(job[5], job[6], summary, agents)
                    allrows.append(summary)
                    agentrows.extend(agents)
                    completed_new += 1
                    work = work_units(job[2])
                    print('@@PROGRESS@@' + json.dumps(dict(group=job[0], replicate=job[1]+1,
                          work_units=work, cached=False, elapsed_seconds=summary['elapsed_seconds'])), flush=True)
            else:
                for job in batch:
                    summary, agents = execute(job[:5])
                    _write_checkpoint(job[5], job[6], summary, agents)
                    allrows.append(summary)
                    agentrows.extend(agents)
                    completed_new += 1
                    work = work_units(job[2])
                    print('@@PROGRESS@@' + json.dumps(dict(group=job[0], replicate=job[1]+1,
                          work_units=work, cached=False, elapsed_seconds=summary['elapsed_seconds'])), flush=True)
            # Checkpoints are authoritative; these summary files are convenient live views.
            if time.monotonic()-last_save >= 5:
                allrows.sort(key=lambda r: (int(r['group']), int(r['replicate'])))
                save(out / 'summary.csv', allrows)
                save(out / 'agents_summary.csv', agentrows)
                last_save=time.monotonic()

    finally:
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)

    allrows.sort(key=lambda r: (int(r['group']), int(r['replicate'])))
    agentrows.sort(key=lambda r: (int(r['group']), int(r['replicate']), int(r['agent'])))
    save(out / 'summary.csv', allrows)
    save(out / 'agents_summary.csv', agentrows)

    # Rebuild survival curves from all completed observations, including resumed jobs.
    grouped = {}
    for row in allrows:
        grouped.setdefault(int(row['group']), []).append(row)
    statistics = []
    for group, rows in grouped.items():
        if rows and int(rows[0].get('n_ants', 1)) == 1 and not int(rows[0].get('input_perturb_q', 0) or 0):
            observations = [(r['first_highway'] if r.get('first_highway') not in ('', None, 'None') else r['step'],
                             r.get('first_highway') not in ('', None, 'None')) for r in rows]
            detected = sum(event for _, event in observations)
            lo, hi = wilson(detected, len(rows))
            statistics.append(dict(group=group, n=len(rows), detected=detected,
                                   probability=detected/len(rows), lower=lo, upper=hi))
            case_dir = out / f'case_{group:04d}'
            case_dir.mkdir(parents=True, exist_ok=True)
            save(case_dir / 'survival.csv', kaplan_meier(observations))
    save(out / 'statistics.csv', statistics)
    print(f'[{args.series or "custom"}] complete: {len(allrows)}/{total_jobs} runs', flush=True)


if __name__ == '__main__':
    main()
