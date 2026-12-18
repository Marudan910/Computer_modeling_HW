"""Integration check: interrupt FAST, resume, verify saved jobs were reused.
Run from project root on POSIX. Does not overwrite an existing output folder.
"""
import json,os,signal,subprocess,sys,time,tempfile
from pathlib import Path
from collections import Counter

def main():
    if os.name!='posix':
        raise SystemExit('Automated interruption check uses POSIX signal groups; manual Ctrl+C works on Windows.')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)/'fast'
        cmd=[sys.executable,'main.py','--research','--profile','fast','--workers','2',
             '--resume','--output',str(root)]
        log=Path(td)/'interrupted.log'
        with log.open('w') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            deadline=time.monotonic()+120
            try:
                while len(list(root.glob('*/_checkpoints/*.json')))<8:
                    if p.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError('No checkpoints before interruption')
                    time.sleep(.05)
                os.killpg(p.pid,signal.SIGINT)
                p.wait(timeout=30)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGKILL);p.wait()
        before={str(x.relative_to(root)):x.stat().st_mtime_ns for x in root.glob('*/_checkpoints/*.json')}
        assert 0<len(before)<100
        t=time.monotonic()
        result=subprocess.run(cmd,capture_output=True,text=True,check=True)
        assert len(list(root.glob('*/complete.json')))==7
        after={str(x.relative_to(root)):x.stat().st_mtime_ns for x in root.glob('*/_checkpoints/*.json')}
        assert len(after)==100
        assert all(after[k]==v for k,v in before.items())
        assert '100.0%' in result.stdout
        mismatch=subprocess.run([*cmd,'--steps','19000'],capture_output=True,text=True)
        assert mismatch.returncode!=0 and 'Resume plan differs' in mismatch.stderr
        print(json.dumps(dict(profile='FAST',interrupted_jobs=len(before),reused_jobs=len(before),
              final_jobs=len(after),completed_series=7,resume_seconds=round(time.monotonic()-t,3),
              plan_mismatch_rejected=True,all_checkpoints_unchanged=True),indent=2))
if __name__=='__main__':main()
