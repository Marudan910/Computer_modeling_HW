import argparse,json
from pathlib import Path
from src.visualization import animate_case
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('config'); p.add_argument('--steps',type=int,required=True); p.add_argument('--stride',type=int,default=8); p.add_argument('--output',default='cycle.gif'); a=p.parse_args()
    if a.steps<1 or a.stride<1: p.error('Positive steps and stride required')
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8'))
    if int(cfg.get('perturb_q',0)) or cfg.get('perturbations_file'): p.error('Animation supports unperturbed cases only')
    animate_case(cfg,a.output,a.steps,a.stride)
