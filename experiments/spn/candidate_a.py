"""Candidate A (exploratory, not frozen): wide-state fixed-key SPN + forced recurrent memory.
Reference uses integer arithmetic throughout; NumPy batch implementation is in experiments.
No cryptographic security claim. The historical fixed public substitution is reused.
"""
from dataclasses import dataclass
from itertools import product
from exact_neuron import D, Neuron, from_stream
from spn_table import _INIT_SBOX
MASK=(1<<64)-1
S=tuple(_INIT_SBOX)
INV=tuple(S.index(i) for i in range(256))
MODES=('full','no_feedback','no_delay','no_coupling','instant_input','linear_control')

def step(s):
    a,b,c,d,e,f,g,h=s
    z=b^c^((d<<7)&MASK)^(e>>3)^((f+g)&MASK)^h
    z=(z&~255)|S[z&255]
    return (z,a,b,c,d,e,f,g)

def inverse_step(s):
    z,a,b,c,d,e,f,g=s
    z=(z&~255)|INV[z&255]
    h=z^b^c^((d<<7)&MASK)^(e>>3)^((f+g)&MASK)
    return (a,b,c,d,e,f,g,h)

class Stream:
    def __init__(self,key):
        if len(key)!=64: raise ValueError('exactly 64 key bytes required')
        self.state=tuple(int.from_bytes(key[i:i+8],'big') for i in range(0,64,8))
        for _ in range(30): self.state=step(self.state)
    def word(self):
        self.state=step(self.state)
        a=0
        for w in self.state: a^=w
        return a
    def _u32(self): return self.word()&D
    def permutation(self,n):
        p=list(range(n))
        for i in range(n-1,0,-1):
            # Deterministic modulo; no uniformity claim for this experimental stream.
            j=self.word()%(i+1); p[i],p[j]=p[j],p[i]
        return tuple(p)

@dataclass(frozen=True)
class Schedule:
    key: bytes
    sbox: tuple
    pboxes: tuple
    neurons: tuple
    @classmethod
    def build(cls,key,R=24,N=32,k=4):
        if (N,k)!=(32,4): raise ValueError('pilot scope: N=32,k=4')
        if not 1<=R<=24: raise ValueError('pilot scope: 1..24 rounds')
        ex=Stream(key); sb=ex.permutation(256); ns=tuple(from_stream(ex,N,k)); ps=tuple(ex.permutation(512) for _ in range(R))
        return cls(key,sb,ps,ns)

def bits(data): return tuple((b>>i)&1 for b in data for i in range(7,-1,-1))
def to_bytes(x): return bytes(sum(x[i+j]<<(7-j) for j in range(8)) for i in range(0,len(x),8))

def forced_neuron(n, h, left,right, u,mode):
    if mode=='linear_control': return (u+sum(h)+left+right)%2
    w,l,r,t=n.coefficients()
    if mode=='instant_input': h=(0,0,0,0); left=right=0
    if mode=='no_delay': h=(h[0],0,0,0)
    if mode=='no_coupling': left=right=0
    return int(sum(a*b for a,b in zip(w,h))+l*left+r*right-t+5*D*D*(2*u-1)>=0)

def project(x):
    y=tuple(a^b for a,b in zip(x[:256],x[256:]))
    # L3^8 = I+rot(168)+rot(248) over characteristic 2.
    return tuple(y[i]^y[(i-168)%256]^y[(i-248)%256] for i in range(256))

def reference(msg,schedule,mode='full',checkpoints=(1,2,4,8,12,24)):
    if len(msg)!=64 or mode not in MODES: raise ValueError('invalid message or mode')
    x=tuple(a^b for a,b in zip(bits(msg),bits(schedule.key)))
    h=[(0,0,0,0) for _ in range(32)]; outs={}
    for r,p in enumerate(schedule.pboxes):
        v=to_bytes(x); z=bits(bytes(schedule.sbox[(b+37*r)&255] for b in v)); z=tuple(z[i] for i in p)
        if mode!='no_feedback':
            y=[forced_neuron(n,h[i],h[(i-1)%32][0],h[(i+1)%32][0],z[i],mode) for i,n in enumerate(schedule.neurons)]
            h=[(y[i],*h[i][:3]) for i in range(32)]
            x=z[:256]+tuple(z[i]^y[(i-256)%32] for i in range(256,512))
        else: x=z
        if r+1 in checkpoints: outs[r+1]=to_bytes(project(x))
    return outs
