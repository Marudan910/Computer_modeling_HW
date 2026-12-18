"""Sparse, exact integer Numba kernel. No finite-grid approximation.

Batches stop at external perturbations; permutations are supplied by the
original Python RNG, so random update order is identical to the reference.
"""
import numpy as np
from numba import njit, types
from numba.typed import Dict, List

I = types.int64
PAIR = types.UniTuple(I, 2)
DX = np.array([0, 1, 0, -1], dtype=np.int64)
DY = np.array([1, 0, -1, 0], dtype=np.int64)

@njit(cache=True)
def key(x, y):
    # Bijective bit mixer avoids systematic hash-table clustering when
    # many visited cells share a y-coordinate.
    z = np.uint64((x << 32) | (y & 0xffffffff))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return np.int64(z ^ (z >> np.uint64(31)))

@njit(cache=True)
def toggle(d, k):
    if k in d:
        del d[k]
    else:
        d[k] = np.uint8(1)

@njit(cache=True)
def load_field(field, points):
    for x, y in points:
        field[key(x, y)] = np.uint8(1)

@njit(cache=True)
def apply_flips(field, initial, points):
    for x, y in points:
        k = key(x,y)
        toggle(field,k)
        toggle(initial,k)

@njit(cache=True)
def batch(field, initial, own, visited, agents, orders, mode, slots):
    ticks, n = orders.shape
    states = np.empty((ticks,n,3), np.int64)
    colors = np.empty((ticks,n), np.uint8)
    totals = np.zeros((ticks,3), np.int64)
    counts = Dict.empty(I,I)
    for t in range(ticks):
        if n>2: counts.clear()
        elif n==2:
            totals[t,0] = int(agents[0,0]==agents[1,0] and agents[0,1]==agents[1,1])
        if mode == 0:
            for i in range(n):
                colors[t,i] = np.uint8(key(agents[i,0],agents[i,1]) in field)
        for j in range(n):
            i = orders[t,j]
            x,y,d = agents[i]
            p = key(x,y)
            if mode != 0:
                colors[t,i] = np.uint8(p in field)
            c = colors[t,i]
            # For one agent, its own flips are exactly the entire field
            # history relative to the externally modified initial field.
            # Thus the interaction statistic is identically zero.
            if n>1:
                group = i//64
                bit = np.uint64(1) << np.uint64(i%64)
                parity = own[group].get(p,np.uint64(0))
                totals[t,1] += int(c) ^ int(p in initial) ^ int((parity & bit)!=0)
                parity ^= bit
                if parity:
                    own[group][p] = parity
                else:
                    del own[group][p]
                visited[p] = visited.get(p,np.uint64(0)) | slots[i]
            else:
                visited[p] = slots[i]
            if n>2:
                previous = counts.get(p,0)
                totals[t,0] += previous
                counts[p] = previous+1
            d = (d+1-2*int(c))%4
            agents[i,0] = x+DX[d]
            agents[i,1] = y+DY[d]
            agents[i,2] = d
            toggle(field,p)
        totals[t,2] = len(visited)
        states[t] = agents
    return states,colors,totals

@njit(cache=True)
def trail_array(visited):
    out = np.empty((len(visited),2),np.uint64)
    j=0
    for p,mask in visited.items():
        out[j,0]=np.uint64(p)
        out[j,1]=mask
        j+=1
    return out

class FastState:
    def __init__(self, field, agents, horizon, jaccard_indices):
        # Packed coordinates are injective in signed 32-bit range. Guard
        # against overflow for *every reachable point* before compiling.
        if any(abs(v)+horizon >= 2**31 for a in agents for v in a[:2]) or any(
                not -2**31 <= v < 2**31 for p in field for v in p):
            raise ValueError('Numba coordinate range exceeded; use --backend python')
        self.field=Dict.empty(I,types.uint8)
        self.initial=Dict.empty(I,types.uint8)
        points=np.asarray(list(field),dtype=np.int64).reshape(-1,2)
        load_field(self.field,points); load_field(self.initial,points)
        self.own=List()
        for _ in range((len(agents)+63)//64):
            self.own.append(Dict.empty(I,types.uint64))
        self.visited=Dict.empty(I,types.uint64)
        self.agents=np.asarray(agents,dtype=np.int64)
        self.slots=np.zeros(len(agents),dtype=np.uint64)
        # More than 64 selected agents: retain the reference backend instead.
        if len(jaccard_indices)>64:
            raise ValueError('Numba supports at most 64 Jaccard agents; use --backend python or sample')
        for slot,i in enumerate(jaccard_indices):
            self.slots[i]=np.uint64(1)<<np.uint64(slot)
        self.n=len(agents)

    def perturb(self, points):
        if any(not -2**31 <= v < 2**31 for p in points for v in p):
            raise ValueError('Numba coordinate range exceeded; use --backend python')
        apply_flips(self.field,self.initial,np.asarray(list(points),dtype=np.int64).reshape(-1,2))

    def advance(self, ticks, mode, rng):
        order=list(range(self.n))
        if mode==2 and self.n>1:
            orders=[]
            for _ in range(ticks):
                o=order.copy(); rng.shuffle(o); orders.append(o)
            orders=np.asarray(orders,dtype=np.int64)
        else:
            orders=np.tile(np.arange(self.n,dtype=np.int64),(ticks,1))
        states,colors,totals=batch(self.field,self.initial,self.own,self.visited,
                                  self.agents,orders,mode,self.slots)
        return states.tolist(), colors.tolist(), totals.tolist()

    def visits(self, indices):
        sets=[set() for _ in indices]
        if not sets: return sets
        for p,mask in trail_array(self.visited).tolist():
            while mask:
                bit=mask & -mask
                sets[bit.bit_length()-1].add(p)
                mask ^= bit
        return sets

def warmup():
    import random
    s=FastState(set(),[(0,0,0),(1,1,1)],2,[0,1])
    s.advance(2,0,random.Random(1))
    s.perturb({(1,1)})
    s.visits([0,1])
