from collections import deque

class Detector:
    """Finite observation, not proof of an infinite highway."""
    def __init__(self,max_period=4096,repeats=10,interval=104,min_observation=1040):
        self.max_period=max_period; self.repeats=repeats; self.interval=interval
        self.min_observation=min_observation
        size=max(max_period*repeats,min_observation)+max_period
        self.words=deque(maxlen=size); self.pos=deque(maxlen=size+1)
        self.active=None; self.events=[]; self.interruptions=0
    def add(self,k,old,color,new,field=None):
        if not self.pos: self.pos.append(old[:2])
        word=2*old[2]+color
        self.words.append(word); self.pos.append(new[:2])
        if self.active:
            a=self.active
            if word != a['word'][(k-1-a['start'])%a['period']]:
                self.events.append(dict(a,end=k-1)); self.active=None; self.interruptions+=1
        if self.active or k%self.interval or len(self.words)<self.min_observation: return
        w=bytes(self.words); n=len(w)
        # Search only offsets that match the terminal signature. Exact bytes comparison.
        z=min(8,n//2); needle=w[-z:]; stop=n-z
        idx=w.rfind(needle,max(0,stop-self.max_period),stop)
        # rfind excludes overlapping matches; test short periods separately.
        candidates=list(range(2,min(z,self.max_period)+1,2))
        while idx>=0:
            p=stop-idx
            if p>z and p%2==0: candidates.append(p)
            idx=w.rfind(needle,max(0,stop-self.max_period),idx+z-1)
        for p in candidates:
            count=max(self.repeats,(self.min_observation+p-1)//p); length=count*p
            if length>n: continue
            block=w[-p:]
            if w[-length:]!=block*count: continue
            start=n-length
            while start and w[start-1]==w[start-1+p]: start-=1
            x,y=self.pos[-1]; a,b=self.pos[-1-p]
            self.active=dict(start=k-n+start,detected=k,period=p,dx=x-a,dy=y-b,word=w[start:start+p],observed_steps=k-(k-n+start))
            break
    def reset(self,k):
        if self.active: self.events.append(dict(self.active,end=k)); self.active=None
        self.words.clear(); self.pos.clear()
    def report(self):
        if not self.active: return dict(regime='undetected',period=None,start=None,detected=None,dx=None,dy=None)
        a=self.active; p=a['period']; dx=a['dx']; dy=a['dy']
        regime='local_cycle' if not(dx or dy) else 'classic' if p==104 and abs(dx)==abs(dy)==2 else 'translated_periodic'
        return dict(regime=regime,**{k:a[k] for k in ('period','start','detected','dx','dy')})
