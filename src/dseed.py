"""D-Seed R1n/R1o: exact independent Python reference (no third-party imports).
Qualification profile only; not a cryptographically certified primitive.
"""
from dataclasses import dataclass
MASK=(1<<64)-1
N=256

def init_table():
    v=list(range(256)); s=0x9E3779B97F4A7C15
    for i in range(255,0,-1):
        s=(6364136223846793005*s+1442695040888963407)&MASK
        j=(s>>33)%(i+1); v[i],v[j]=v[j],v[i]
    return tuple(v)
S=init_table(); INV=tuple(S.index(i) for i in range(256))

def transition(state):
    a,b,c,d,e,f,g,h=state
    t=b^c^((d<<7)&MASK)^(e>>3)^((f+g)&MASK)^h
    return ((t&~255)|S[t&255],a,b,c,d,e,f,g)

def reverse_transition(state):
    t,a,b,c,d,e,f,g=state
    t=(t&~255)|INV[t&255]
    return a,b,c,d,e,f,g,t^b^c^((d<<7)&MASK)^(e>>3)^((f+g)&MASK)

class Words:
    def __init__(self,key):
        check64(key,'key'); self.state=tuple(int.from_bytes(key[j:j+8],'big') for j in range(0,64,8))
        for _ in range(30): self.state=transition(self.state)
    def next(self):
        self.state=transition(self.state); value=0
        for x in self.state: value^=x
        return value
    def perm(self):
        p=list(range(N))
        for i in range(N-1,0,-1):
            j=self.next()%(i+1); p[i],p[j]=p[j],p[i]
        return tuple(p)

def check64(value,label):
    if not isinstance(value,bytes) or len(value)!=64: raise ValueError(label+' must be exactly 64 bytes')

def unpack(data): return tuple((byte>>i)&1 for byte in data for i in range(7,-1,-1))
def pack(v): return bytes(sum(v[j+k]<<(7-k) for k in range(8)) for j in range(0,len(v),8))
def rol(v,n):
    n%=len(v); return v[-n:]+v[:-n] if n else v

def xor(*vectors):
    out=list(vectors[0])
    for v in vectors[1:]:
        for j,b in enumerate(v): out[j]^=b
    return tuple(out)

@dataclass(frozen=True)
class Schedule:
    key: bytes
    weights: tuple
    biases: tuple
    p: tuple
    q: tuple
    masks: tuple
    def encode(self):
        # Canonical qualification encoding, excludes key and unused rewiring permutations.
        return (bytes((w+1)//2 for row in self.weights for w in row)+bytes(b+2 for b in self.biases)+
                b''.join(bytes(p) for p in self.p)+b''.join(bytes(q) for q in self.q)+
                b''.join(pack(m) for m in self.masks))

def schedule(key):
    e=Words(key)
    weights=tuple(tuple(1 if e.next()&1 else -1 for _ in range(6)) for _ in range(N))
    order=e.perm(); biases=tuple((-2,0,2)[0 if i<64 else 1 if i<192 else 2] for i in order)
    p=tuple(e.perm() for _ in range(24)); q=tuple(e.perm() for _ in range(24))
    masks=tuple(tuple(e.next()&1 for _ in range(N)) for _ in range(24))
    return Schedule(key,weights,biases,p,q,masks)

def trace(message,sc,rounds=8):
    check64(message,'message')
    if type(rounds) is not int or not 1<=rounds<=24: raise ValueError('rounds must be integer 1..24')
    x=unpack(message); z=xor(x,unpack(sc.key)); a,c=z[:N],z[N:]
    h=(a,c,rol(a,7),rol(c,7)); ff=xor(x[:N],x[N:]); outputs={}
    for r in range(rounds):
        v=tuple(c[j] for j in sc.p[r]); u=xor(v,rol(v,1),rol(v,7),sc.masks[r]); y=[]
        for i in range(N):
            t=(h[0][i],h[1][i],h[2][i],h[3][i],h[0][(i-1)%N],h[0][(i+1)%N])
            y.append(int(3*(2*u[i]-1)+sum(w*(2*b-1) for w,b in zip(sc.weights[i],t))+sc.biases[i]>0))
        y=tuple(y); a,c=c,xor(a,tuple(y[j] for j in sc.q[r])); h=(y,)+h[:3]
        w=xor(a,c,ff); outputs[r+1]=pack(xor(w,rol(w,168),rol(w,248)))
    return outputs

def compress(message,key,rounds=8): return trace(message,schedule(key),rounds)[rounds]
