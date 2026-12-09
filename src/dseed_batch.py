"""NumPy implementation of same fixed D-Seed profile, no change to algorithm."""
import numpy as np
from dseed import N,Schedule

def prepare(sc):
    p=np.array(sc.p,dtype=np.intp);q=np.array(sc.q,dtype=np.intp)
    masks=np.array(sc.masks,dtype=np.uint8); weights=np.array(sc.weights,dtype=np.int16)
    idx=((np.arange(128)[:,None]>>np.arange(7))&1).astype(np.int16)
    tab=(((2*idx[:,:6]-1)@weights.T+3*(2*idx[:,6,None]-1)+np.array(sc.biases,dtype=np.int16))>0).T.astype(np.uint8)
    return p,q,masks,tab

def batch(messages,sc,rounds=8,prepared=None):
    if type(rounds) is not int or not 1<=rounds<=24: raise ValueError('rounds must be integer 1..24')
    if messages.ndim!=2 or messages.shape[1]!=64 or messages.dtype!=np.uint8: raise ValueError('expected uint8 (n,64)')
    x=np.unpackbits(messages,axis=1,bitorder='big'); z=x^np.unpackbits(np.frombuffer(sc.key,np.uint8));a=z[:,:N].copy();c=z[:,N:].copy();h=[a.copy(),c.copy(),np.roll(a,7,1),np.roll(c,7,1)];ff=x[:,:N]^x[:,N:];out={}
    p,q,masks,tab=prepare(sc) if prepared is None else prepared; ids=np.arange(N)
    for r in range(rounds):
        v=c[:,p[r]];u=v^np.roll(v,1,1)^np.roll(v,7,1)^masks[r];ix=u<<6
        for j,t in enumerate(h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]): ix|=t<<j
        y=tab[ids,ix];a,c=c,a^y[:,q[r]];h=[y]+h[:3]
        w=a^c^ff;out[r+1]=np.packbits(w^np.roll(w,168,1)^np.roll(w,248,1),axis=1,bitorder='big')
    return out
