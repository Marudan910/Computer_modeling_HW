from collections import Counter
from dataclasses import dataclass
import random

DIR = ((0,1),(1,0),(0,-1),(-1,0))

def flip(field, p):
    if p in field: field.remove(p)
    else: field.add(p)

@dataclass
class Model:
    black: set
    agents: list
    mode: int = 0

    def step(self, rng=None):
        n = len(self.agents)
        if n == 1:
            if self.mode == 2 and rng is None: raise ValueError('Random mode needs RNG')
            x,y,d=self.agents[0]; p=(x,y); c=int(p in self.black)
            d=(d+1-2*c)%4; dx,dy=DIR[d]
            self.agents[0]=(x+dx,y+dy,d); flip(self.black,p)
            return [c],[0]
        old = self.agents.copy()
        colors = [0]*n
        order = list(range(n))
        if self.mode == 2:
            if rng is None: raise ValueError('Random mode needs RNG')
            rng.shuffle(order)
        if self.mode == 0:
            colors = [int((x,y) in self.black) for x,y,d in old]
        for i in order:
            x,y,d = old[i]
            if self.mode != 0: colors[i] = int((x,y) in self.black)
            d = (d+1-2*colors[i])%4
            dx,dy = DIR[d]
            self.agents[i] = (x+dx,y+dy,d)
            flip(self.black,(x,y))
        return colors, order

    def reverse(self, order=None):
        if self.mode == 0:
            previous = [(x-DIR[d][0],y-DIR[d][1],d) for x,y,d in self.agents]
            for x,y,d in previous: flip(self.black,(x,y))
            self.agents = [(x,y,(d-1+2*int((x,y) in self.black))%4) for x,y,d in previous]
        else:
            if order is None:
                if self.mode == 2: raise ValueError('Order required')
                order = range(len(self.agents))
            for i in reversed(list(order)):
                x,y,d = self.agents[i]; dx,dy = DIR[d]; p=(x-dx,y-dy)
                flip(self.black,p)
                self.agents[i]=(*p,(d-1+2*int(p in self.black))%4)

    def key(self):
        return frozenset(self.black),tuple(self.agents)
