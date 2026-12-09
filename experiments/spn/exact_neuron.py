"""Exact rational interpretation of historical parameter formulas, not a new hash."""
from dataclasses import dataclass
D=(1<<32)-1
@dataclass(frozen=True)
class Neuron:
    weights: tuple[int,...]
    theta: int
    cs: int
    cl: int
    cr: int
    def coefficients(self):
        k=len(self.weights)
        return (tuple(5*(2*self.cs)*(4*u-2*D) for u in self.weights),
                5*D*(4*self.cl-2*D), 5*D*(4*self.cr-2*D),
                D*(6*k*self.theta-3*k*D))
    def evaluate(self,bits):
        w,l,r,t=self.coefficients()
        if len(bits)!=len(w)+2 or any(x not in (0,1) for x in bits): raise ValueError('invalid bits')
        return int(sum(a*x for a,x in zip(w,bits[:-2]))+l*bits[-2]+r*bits[-1]>=t)
def from_stream(exp,N,k):
    w=[[exp._u32() for _ in range(k)] for _ in range(N)]
    t=[exp._u32() for _ in range(N)]
    c=[[exp._u32() for _ in range(N)] for _ in range(3)]
    return [Neuron(tuple(w[i]),t[i],*(x[i] for x in c)) for i in range(N)]
def autonomous_step(state, neurons):
    N=len(neurons); k=len(neurons[0].weights)
    return tuple(x for i,n in enumerate(neurons) for x in (n.evaluate(state[i*k:(i+1)*k]+(state[((i-1)%N)*k],state[((i+1)%N)*k])),*state[i*k:i*k+k-1]))
def cycle(state,neurons,limit):
    seen={}
    for t in range(limit+1):
        if state in seen: return {'resolved':True,'transient':seen[state],'period':t-seen[state]}
        if t==limit: break
        seen[state]=t; state=autonomous_step(state,neurons)
    return {'resolved':False,'transient':None,'period':None,'budget':limit}
