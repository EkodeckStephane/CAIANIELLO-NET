"""Matched neuron controls and stratified equal-half differences; reference unchanged."""
import itertools,json,math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import production as p, structured as st, temporal_sensitivity as ts
from dseed import trace
OUT=p.OUT/'final_diagnostics';OUT.mkdir(exist_ok=True)
ROUNDS=(2,4,6,8,12,24);MODES=('D3','copy','parity','LUT3_0','LUT3_1','nonlinear','memoryless3','shallow3','D3_frozen');FIELDS=('order1','order2','order4');WEIGHTS=(2,4,8,16,32,64,128,256)
def save(n,x):(OUT/n).write_text(json.dumps(x,indent=2)+'\n')
def evaluate(x,sc,mode,t):
 z=x^np.unpackbits(np.frombuffer(sc.key,np.uint8));a=z[:,:256].copy();c=z[:,256:].copy();ff=x[:,:256]^x[:,256:];h=[a.copy(),c.copy(),np.roll(a,7,1),np.roll(c,7,1)];out={};perm,q,mask=np.array(sc.p),np.array(sc.q),np.array(sc.masks,np.uint8)
 for r in range(24):
  v=c[:,perm[r]];u=v^np.roll(v,1,1)^np.roll(v,7,1)^mask[r];taps=h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]
  if mode=='shallow3':taps=[h[0]]+[np.roll(h[0],j,1) for j in (2,3,4)]+taps[4:]
  if mode=='memoryless3':taps=[np.roll(u,j,1) for j in (1,3,5,7,11,13)]
  ix=u<<6
  for j,w in enumerate(taps):ix|=w<<j
  y=t[ts.IDS,ix];a,c=c,a^y[:,q[r]]
  if mode!='D3_frozen':h=[y]+h[:3]
  if r+1 in ROUNDS:
   w=a^c^ff;out[r+1]=w^np.roll(w,168,1)^np.roll(w,248,1)
 return out
def control(k):
 rng=np.random.default_rng(np.random.SeedSequence([20261209091,k]));key=rng.bytes(64);sc,tabs=ts.setup(key);tabs['copy']=np.tile(ts.BITS[:,6],(256,1)).astype(np.uint8);tabs['D3_frozen']=tabs['D3']
 for j in range(2):
  lr=np.random.default_rng(np.random.SeedSequence([20261209092,k,j]));tabs[f'LUT3_{j}']=np.array([lr.permutation(t) for t in tabs['D3']],np.uint8);assert np.array_equal(tabs[f'LUT3_{j}'].sum(1),tabs['D3'].sum(1))
 u=np.unpackbits(np.frombuffer(rng.bytes(64),np.uint8));half=np.unpackbits(np.frombuffer(rng.bytes(32),np.uint8));rows=[]
 for name,msg in [('uniform',u),('duplicated',np.tile(half,2))]:
  ij=np.array([rng.choice(512,2,False) for _ in range(64)]);cubes=np.array([rng.choice(512,4,False) for _ in range(16)]);x=np.tile(msg,(833,1));x[1:513]^=np.eye(512,dtype=np.uint8);x[513+np.arange(64),ij[:,0]]^=1;x[513+np.arange(64),ij[:,1]]^=1
  for j,cube in enumerate(cubes):
   for v in range(16):
    for i in range(4):
     if v>>i&1:x[577+16*j+v,cube[i]]^=1
  for mode in MODES:
   out=evaluate(x,sc,mode,tabs[mode])
   if mode=='D3':
    ref=trace(np.packbits(msg).tobytes(),sc,24);assert all(np.packbits(out[r][0]).tobytes()==ref[r] for r in ROUNDS)
   for r,z in out.items():
    d=z[1:513]^z[0];m=z[0]^z[ij[:,0]+1]^z[ij[:,1]+1]^z[513:577];f=np.bitwise_xor.reduce(z[577:].reshape(16,16,256),axis=1)
    if mode in ('copy','parity'):assert not m.any() and not f.any()
    rows.append(dict(key=k,message_type=name,mode=mode,round=r,**{label:float(np.abs(v.mean(-1)-.5).mean()*100) for label,v in zip(FIELDS,(d,m,f))}))
 return rows
def stratified(arg):
 kind,k=arg;key=p.fixture(kind+'-key',k);m=np.frombuffer(p.fixture('sac-messages',k,128*64),np.uint8).reshape(128,64) if kind=='sac' else st.messages(k);s=p.schedule(key);base=p.raw(key,s,p.bitslice(m),0);rng=np.random.default_rng(np.random.SeedSequence([20261209093,int(kind=='structured'),k]));ret=[]
 for w in WEIGHTS:
  n=1 if w==256 else 32;masks=np.zeros((128,n,256),np.uint8)
  for mi in range(128):
   seen=set()
   for j in range(n):
    while True:
     idx=tuple(sorted(rng.choice(256,w,replace=False).tolist()))
     if idx not in seen:seen.add(idx);break
    masks[mi,j,list(idx)]=1
  mask=np.packbits(masks,axis=-1);pert=(m[:,None,:]^np.concatenate([mask,mask],axis=-1)).reshape(-1,64);out=p.raw(key,s,p.bitslice(pert),0).reshape(3,128,n,32);d=np.unpackbits(out^base[:,:,None,:],axis=-1).sum(-1);hist=[np.bincount(v.ravel().astype(int),minlength=257).tolist() for v in d];ret.append(dict(cohort=kind,key=k,weight=w,pairs=128*n,minimum=d.min((1,2)).tolist(),zero=(d==0).sum((1,2)).tolist(),hist=hist))
 return ret
def summary(rows):
 rng=np.random.default_rng(20261209094);draw=rng.integers(0,16,(10000,16));out=[];paired=[]
 def arr(mode,r,field):return np.array([np.mean([x[field] for x in rows if x['key']==k and x['mode']==mode and x['round']==r]) for k in range(16)])
 for mode,r in itertools.product(MODES,ROUNDS):
  q=dict(mode=mode,round=r);delta=dict(mode=mode,round=r)
  for field in FIELDS:
   v=arr(mode,r,field);z=arr('D3',r,field)-v;q[field]=[float(v.mean()),*np.quantile(v[draw].mean(1),[.025,.975]).tolist()];delta[field]=[float(z.mean()),*np.quantile(z[draw].mean(1),[.025,.975]).tolist()]
  out.append(q);paired.append(delta)
 return dict(random_reference_pct=100*math.comb(256,128)/2**257,summary=out,paired_D3_minus_control=paired)
if __name__=='__main__':
 with ProcessPoolExecutor(4) as e:rows=[v for group in e.map(control,range(16)) for v in group]
 save('controls_rows.json',rows);save('controls_summary.json',summary(rows));print('controls complete',len(rows),flush=True)
 with ProcessPoolExecutor(4) as e:rows=[v for group in e.map(stratified,itertools.product(('sac','structured'),range(16))) for v in group]
 save('stratified_rows.json',rows);sr=[]
 for kind,w in itertools.product(('sac','structured'),WEIGHTS):
  x=[v for v in rows if v['cohort']==kind and v['weight']==w];sr.append(dict(cohort=kind,weight=w,pairs=sum(v['pairs'] for v in x),minimum=np.min([v['minimum'] for v in x],axis=0).tolist(),zero=np.sum([v['zero'] for v in x],axis=0).tolist()))
 save('stratified_summary.json',sr);print('stratified complete',sum(x['pairs'] for x in sr),flush=True)
