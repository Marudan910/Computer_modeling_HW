class ExactCycle:
    """Detect the first return to the current epoch's full initial state.

    Both deterministic update maps are bijections, so any eventual cycle
    must contain the initial state. No transient or intermediate-state cache
    is necessary. A return proves periodicity until the next perturbation.
    """
    def __init__(self,model,k=0):
        self.origin=k
        self.length=0
        self.field=frozenset(model.black)
        self.agents=tuple(model.agents)
        self.period=None

    def add(self,model):
        if self.period is not None:
            return self.period
        self.length+=1
        if len(model.black)==len(self.field) and tuple(model.agents)==self.agents and model.black==self.field:
            self.period=self.length
        return self.period
