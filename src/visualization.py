import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_run(history,model,path):
    k=[r['step'] for r in history]
    for key in ('black_cells','visited_cells','msd','gyration_radius','polarization','highway_fraction','interaction_field','collision_count'):
        fig,ax=plt.subplots(); ax.plot(k,[float('nan') if r[key] is None else r[key] for r in history]); ax.set(xlabel='Tick',ylabel=key); ax.grid(alpha=.3); fig.tight_layout(); fig.savefig(path/f'{key}.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots()
    if model.black:
        x,y=zip(*model.black); ax.scatter(x,y,s=2,marker='s',c='black')
    x,y,d=zip(*model.agents); ax.scatter(x,y,s=20,c='red'); ax.set_aspect('equal'); ax.set(xlabel='x',ylabel='y'); fig.tight_layout(); fig.savefig(path/'field.png',dpi=160); plt.close(fig)

def animate_case(cfg,path,steps,stride=8):
    from .initial_conditions import make
    from .model import Model
    import random
    from PIL import Image,ImageDraw
    rng=random.Random(int(cfg['seed'])); b,a=make(cfg,rng); m=Model(b,a,int(cfg['update_mode']))
    frames=[]; points=set(b)|{v[:2] for v in a}; snapshots=[]
    for k in range(steps+1):
        if k%stride==0 or k==steps:
            snapshots.append((k,m.black.copy(),m.agents.copy())); points.update(m.black); points.update(v[:2] for v in m.agents)
        if k<steps: m.step(rng)
    xmin=min(x for x,y in points)-1; xmax=max(x for x,y in points)+1; ymin=min(y for x,y in points)-1; ymax=max(y for x,y in points)+1
    scale=max(1,min(24,480//max(xmax-xmin+1,ymax-ymin+1)))
    w=(xmax-xmin+1)*scale; h=(ymax-ymin+1)*scale
    colors=['#2879cf','#d97736','#29946d','#9c51b6']
    for k,b,a in snapshots:
        im=Image.new('RGB',(w,h+28),'white'); draw=ImageDraw.Draw(im)
        def pos(x,y): return (x-xmin)*scale,(ymax-y)*scale
        for x,y in b:
            u,v=pos(x,y); draw.rectangle((u,v,u+scale-1,v+scale-1),fill='#242424')
        for i,(x,y,d) in enumerate(a):
            u,v=pos(x,y); draw.ellipse((u,v,u+scale-1,v+scale-1),fill=colors[i%4]); dx,dy=((0,-1),(1,0),(0,1),(-1,0))[d]; draw.line((u+scale/2,v+scale/2,u+scale/2+dx*scale/2,v+scale/2+dy*scale/2),fill='white',width=max(1,scale//5))
        draw.text((4,h+5),f'Tick {k}',fill='black'); frames.append(im)
    frames[0].save(path,save_all=True,append_images=frames[1:],duration=80,loop=0)
