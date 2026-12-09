"""Replay the current-input weight/history-readout ablation used in the paper.
The main construction is unchanged. Run: python experiments/temporal_sensitivity.py
Outputs go to generated/temporal_tradeoff/. Timing is excluded from exact checks.
"""
from pathlib import Path
import itertools, json, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dseed import schedule
OUT=ROOT/'generated/temporal_tradeoff'; OUT.mkdir(parents=True,exist_ok=True)
N=256; IDS=np.arange(N); BITS=((np.arange(128)[:,None]>>np.arange(7))&1).astype(np.int16)
MODES=('D1','D3','shallow1','shallow3','nonlinear','parity','memoryless3','LUT1')
ROUNDS=(2,4,6,8,12); READ=('base','history')

def table(a,s,b):
    return (((2*BITS[:,:6]-1)@s.T+a*(2*BITS[:,6,None]-1)+b)>0).T.astype(np.uint8)

def setup(key):
    sc=schedule(key); s=np.array(sc.weights,np.int16); b=np.array(sc.biases,np.int16)
    t1=table(1,s,b); t3=table(3,s,b)
    rng=np.random.default_rng(np.random.SeedSequence([20261207163,*np.frombuffer(key,dtype='<u4').tolist()]))
    lut=np.array([rng.permutation(row) for row in t1],np.uint8)
    nl=np.tile(BITS[:,3]^BITS[:,6]^(BITS[:,[0,1,2,4,5]].sum(1)>=3),(N,1)).astype(np.uint8)
    parity=np.tile(BITS.sum(1)%2,(N,1)).astype(np.uint8)
    return sc,dict(D1=t1,D3=t3,shallow1=t1,shallow3=t3,nonlinear=nl,parity=parity,memoryless3=t3,LUT1=lut)

def evaluate(x,sc,mode,t):
    z=x^np.unpackbits(np.frombuffer(sc.key,np.uint8)); a=z[:,:N].copy(); c=z[:,N:].copy(); ff=x[:,:N]^x[:,N:]
    h=[a.copy(),c.copy(),np.roll(a,7,1),np.roll(c,7,1)]; out={}
    p,q,mask=np.array(sc.p),np.array(sc.q),np.array(sc.masks,np.uint8)
    for r in range(12):
        v=c[:,p[r]];u=v^np.roll(v,1,1)^np.roll(v,7,1)^mask[r]
        ts=h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]
        if mode.startswith('shallow'): ts=[h[0]]+[np.roll(h[0],j,1) for j in (2,3,4)]+ts[4:]
        if mode=='memoryless3': ts=[np.roll(u,j,1) for j in (1,3,5,7,11,13)]
        ix=u<<6
        for j,w in enumerate(ts): ix|=w<<j
        y=t[IDS,ix]; a,c=c,a^y[:,q[r]]; h=[y]+h[:3]
        if r+1 in ROUNDS:
            w=a^c^ff; wh=w^np.roll(h[1],1,1)^np.roll(h[2],7,1)^np.roll(h[3],19,1)
            out[r+1]=(w^np.roll(w,168,1)^np.roll(w,248,1),wh^np.roll(wh,168,1)^np.roll(wh,248,1))
    return out

def trial(k):
    rng=np.random.default_rng(np.random.SeedSequence([20261207162,k])); key=rng.bytes(64); sc,tabs=setup(key)
    uniform=np.unpackbits(np.frombuffer(rng.bytes(64),np.uint8)); half=np.unpackbits(np.frombuffer(rng.bytes(32),np.uint8)); rows=[]
    for name,msg in [('uniform',uniform),('duplicated',np.tile(half,2))]:
        ij=np.array([rng.choice(512,2,False) for _ in range(32)]); cubes=np.array([rng.choice(512,4,False) for _ in range(8)])
        x=np.tile(msg,(673,1)); x[1:513]^=np.eye(512,dtype=np.uint8); x[513+np.arange(32),ij[:,0]]^=1; x[513+np.arange(32),ij[:,1]]^=1
        for j,cube in enumerate(cubes):
            for v in range(16):
                for i in range(4):
                    if v>>i&1: x[545+16*j+v,cube[i]]^=1
        for mode in MODES:
            o=evaluate(x,sc,mode,tabs[mode])
            for r in ROUNDS:
                for j,read in enumerate(READ):
                    z=o[r][j]; d=z[1:513]^z[0]; m=z[0]^z[ij[:,0]+1]^z[ij[:,1]+1]^z[513:545]; f=np.bitwise_xor.reduce(z[545:].reshape(8,16,N),axis=1)
                    rows.append(dict(key=k,message_type=name,mode=mode,readout=read,round=r,mae=float(abs(d.mean(-1)-.5).mean()),mixed_mae=float(abs(m.mean(-1)-.5).mean()),fourth_mae=float(abs(f.mean(-1)-.5).mean()),output_mae=float(abs(d.mean(0)-.5).mean())))
    return rows

def local_math():
    out={}
    for a in (1,3):
        for b in (-2,0,2):
            d=0;n=0; influence=np.zeros(7,np.int64);weight=0
            for signs in itertools.product((-1,1),repeat=6):
                tt=np.array([int(a*(2*((i>>6)&1)-1)+sum(s*(2*((i>>j)&1)-1) for j,s in enumerate(signs))+b>0) for i in range(128)])
                assert np.array_equal(tt,table(a,np.array([signs]),np.array([b]))[0]);weight+=int(tt.sum())
                for v in range(8):
                    c=a*(2*((v>>2)&1)-1)+signs[4]*(2*(v&1)-1)+signs[5]*(2*((v>>1)&1)-1)+b
                    got=int(tt[16*v:16*v+16].sum()%2);assert got==int(abs(c)<=3);d+=got;n+=1
                for j in range(7):influence[j]+=np.count_nonzero(tt!=tt[np.arange(128)^(1<<j)])
            out[f'a{a}_b{b}']=dict(joint4=d/n,weight=weight/64,influences=(influence/(64*128)).tolist(),conditional_checks=n)
    return dict(checks=49152,conditional_checks=3072,results=out)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    math=local_math(); frozen_math=json.loads((ROOT/'results/temporal_tradeoff/compression_R1p_math.json').read_text()); assert math==frozen_math
    with ProcessPoolExecutor(max_workers=4) as e: rows=[r for batch in e.map(trial,range(8)) for r in batch]
    agg={}; frozen=json.loads((ROOT/'results/temporal_tradeoff/compression_R1p.json').read_text())['aggregates']; checks=0
    for mode in MODES:
        for read in READ:
            name=mode+'_'+read; group=[x for x in rows if x['mode']==mode and x['readout']==read]
            agg[name]={str(r):{v:float(np.mean([x[v] for x in group if x['round']==r])) for v in ('mae','mixed_mae','fourth_mae','output_mae')} for r in ROUNDS}
            agg[name]['primary']=float(np.mean([x['mae'] for x in group if x['round'] in (2,4,6,8)])*100)
            for r in ROUNDS:
                for v,value in agg[name][str(r)].items():assert np.isclose(value,frozen[name][str(r)][v],rtol=0,atol=1e-14),(name,r,v,value,frozen[name][str(r)][v]);checks+=1
            assert np.isclose(agg[name]['primary'],frozen[name]['primary'],rtol=0,atol=1e-12);checks+=1
    (OUT/'replayed.json').write_text(json.dumps(dict(aggregates=agg,math=math,checks=checks),indent=2));print(f'Local enumeration and {checks} frozen aggregate values agree.')
