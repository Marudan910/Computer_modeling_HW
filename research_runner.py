"""Top-level research orchestration with live progress, ETA and resumable jobs."""
import hashlib
import json
import queue
import subprocess
import sys
import threading
import time
import shutil
from pathlib import Path

from src.research import research_cases, work_units

MARKER = '@@PROGRESS@@'


def _duration(seconds):
    if seconds is None or seconds < 0:
        return 'расчёт...'
    seconds = int(seconds)
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f'{days}д {hours:02d}:{minutes:02d}:{seconds:02d}'
    if hours:
        return f'{hours:02d}:{minutes:02d}:{seconds:02d}'
    return f'{minutes:02d}:{seconds:02d}'


def _series_budget(series, base, args):
    jobs = 0
    work = 0
    for override in research_cases(series, args.profile):
        cfg = dict(base, **override)
        steps = int(args.steps or cfg.get('max_steps', base.get('max_steps', 20000)))
        n = int(cfg.get('n_ants', base.get('n_ants', 1)))
        reps = int(args.repetitions if args.repetitions is not None and int(override.get('repetitions', 1)) > 1
                   else override.get('repetitions', 1))
        jobs += reps
        work += reps * work_units(dict(cfg,max_steps=steps))
    return jobs, work


def _render_progress(done_jobs, total_jobs, done_work, total_work,
                     measured_work, elapsed, series, force=False, last_update=None):
    fraction = min(1.0, done_work / total_work) if total_work else 1.0
    if not force: fraction=min(fraction,.999)
    width = 26
    filled = int(width * fraction)
    bar = '#' * filled + '-' * (width-filled)
    eta = 0 if force else None
    # Wait for enough real work before trusting the initial throughput estimate.
    if fraction < .999 and measured_work >= max(100_000, total_work * 0.005) and elapsed > 5:
        measured_elapsed = last_update if last_update is not None else elapsed
        rate = measured_work / max(measured_elapsed, .001)
        if rate > 0:
            estimate = (total_work-done_work) / rate - (elapsed-measured_elapsed)
            eta = estimate if estimate>0 else None
    line = (f'\r[{bar}] {fraction*100:5.1f}% | {done_jobs}/{total_jobs} запусков '
            f'| серия {series} | прошло {_duration(elapsed)} | ETA {_duration(eta)}')
    print(line, end='', flush=True)
    if force:
        print('', flush=True)


def _run_child(cmd, series, state):
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, bufsize=1, cwd=Path(__file__).resolve().parent)
    lines = queue.Queue()

    def reader():
        try:
            for line in proc.stdout:
                lines.put(line.rstrip('\n'))
        finally:
            lines.put(None)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    exit_seen_at = None
    while True:
        try:
            line = lines.get(timeout=1.0)
        except queue.Empty:
            code_now = proc.poll()
            if code_now is not None:
                if exit_seen_at is None:
                    exit_seen_at = time.monotonic()
                elif time.monotonic() - exit_seen_at > 2.0:
                    break
            _render_progress(state['done_jobs'], state['total_jobs'], state['done_work'],
                             state['total_work'], state['measured_work'],
                             time.monotonic()-state['start'], series,last_update=state.get('last_update'))
            continue
        if line is None:
            break
        if line.startswith(MARKER):
            try:
                event = json.loads(line[len(MARKER):])
                state['done_jobs'] += 1
                units = int(event.get('work_units', 0))
                state['done_work'] += units
                if not event.get('cached', False):
                    state['measured_work'] += units
                    state['last_update']=time.monotonic()-state['start']
                _render_progress(state['done_jobs'], state['total_jobs'], state['done_work'],
                                 state['total_work'], state['measured_work'],
                                 time.monotonic()-state['start'], series,last_update=state.get('last_update'))
            except (ValueError, TypeError, KeyError):
                print(line, flush=True)
        else:
            if line.strip():
                print(f'[{series}] {line}', flush=True)
    thread.join(timeout=1.0)
    code = proc.wait()
    if code:
        raise subprocess.CalledProcessError(code, cmd)


def run_research(args, base):
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    design = {s: list(research_cases(s, args.profile)) for s in 'ABCDEFG'}
    manifest = dict(version='3.2', profile=args.profile, base=base, steps=args.steps,
                    repetitions=args.repetitions, design=design)
    files={}
    for cfg in [base]+[dict(base,**c) for cs in design.values() for c in cs]:
        for name in ('agents_file','perturbations_file'):
            if cfg.get(name):
                path=Path(cfg[name])
                if str(path) not in files: files[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest['input_file_hashes']=files
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=str).encode()).hexdigest()
    manifest_path=root/'research_manifest.json'
    if args.resume and manifest_path.exists():
        previous=json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous != manifest:
            raise SystemExit('Resume plan differs. Choose a new output directory or restore original options.')
    tmp=manifest_path.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    tmp.replace(manifest_path)

    budgets = {s: _series_budget(s, base, args) for s in 'ABCDEFG'}
    total_jobs = sum(v[0] for v in budgets.values())
    total_work = sum(v[1] for v in budgets.values())
    state = dict(done_jobs=0, total_jobs=total_jobs, done_work=0, total_work=total_work,
                 measured_work=0, start=time.monotonic())

    print(f'План V3.2 {args.profile.upper()}: {total_jobs} запусков; {total_work/1e9:.3f} млрд агент-тактов (включая контроль).', flush=True)
    print('ETA уточняется по фактической скорости; прогресс учитывает объём работы, а не только число файлов.', flush=True)

    for s in 'ABCDEFG':
        jobs_s, work_s = budgets[s]
        dest = root/s
        marker = dest/'complete.json'
        if args.resume and marker.exists():
            try:
                if json.loads(marker.read_text(encoding='utf-8')).get('signature') == signature and (dest/'summary.csv').exists():
                    state['done_jobs'] += jobs_s
                    state['done_work'] += work_s
                    _render_progress(state['done_jobs'], total_jobs, state['done_work'], total_work,
                                     state['measured_work'], time.monotonic()-state['start'], s)
                    print(f'[{s}] серия уже завершена — пропускаю.', flush=True)
                    continue
            except (OSError, ValueError):
                pass
            # A completion marker for another plan must never be mixed with this one.
            marker.unlink(missing_ok=True)
        elif not args.resume:
            shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True, exist_ok=True)

        cmd = [sys.executable, 'main.py', '--config', str(Path(args.config).resolve()),
               '--series', s, '--design', '--workers', str(args.workers),
               '--no-plots', '--profile', args.profile, '--backend', args.backend, '--output', str(dest)]
        if args.steps:
            cmd += ['--steps', str(args.steps)]
        if args.repetitions:
            cmd += ['--repetitions', str(args.repetitions)]
        if args.resume:
            cmd.append('--resume')
        marker.unlink(missing_ok=True)
        print(f'\nНачинаю серию {s}: {jobs_s} запусков.', flush=True)
        _run_child(cmd, s, state)
        print(f'\n[{s}] Построение графиков...',flush=True)
        subprocess.run([sys.executable, 'analyze.py', str(dest)], check=True,
                       cwd=Path(__file__).resolve().parent)
        tmp=marker.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(signature=signature)), encoding='utf-8')
        tmp.replace(marker)

    print('\nФормирование итогового отчёта...',flush=True)
    subprocess.run([sys.executable, 'research_report.py', str(root)], check=True,
                   cwd=Path(__file__).resolve().parent)
    _render_progress(total_jobs, total_jobs, total_work, total_work, state['measured_work'],
                     time.monotonic()-state['start'], 'готово', force=True)
    print(f'Исследование завершено. Результаты: {root}', flush=True)

def print_plan(args,base):
    print('Profile:',args.profile.upper())
    jobs=work=0
    for series in 'ABCDEFG':
        j,w=_series_budget(series,base,args)
        print(f'{series}: {j:4d} runs | {w:12,d} agent-ticks')
        jobs+=j; work+=w
    print(f'Total: {jobs} runs | {work:,} agent-ticks')
