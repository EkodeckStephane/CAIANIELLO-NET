"""Post hoc targeted diagnostics; no change to the reference transform."""
import sys,json,csv,hashlib,itertools
from pathlib import Path
import numpy as np
from scipy.stats import binom
from concurrent.futures import ProcessPoolExecutor
import production as p, structured as st, q04 as q, temporal_sensitivity as ts
from dseed import schedule
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'generated/targeted'; OUT.mkdir(parents=True,exist_ok=True)
def write(name,data): (OUT/name).write_text(json.dumps(data,indent=2)+'\n')
def local():
 x=ts.BITS; idx=np.arange(128); ret=[]
 for a,b in itertools.product((1,3,5),(-2,0,2)):
  f=ts.table(a,np.ones((1,6),np.int16),np.array([b]))[0]; W=[int(np.sum(1-2*(f^((x@((j>>np.arange(7))&1))%2)).astype(np.int16))) for j in idx]; anf=f.copy()
  for j in range(7):
   ii=idx[(idx>>j)&1==1];anf[ii]^=anf[ii^(1<<j)]
  ret.append(dict(a=a,b=b,weight=int(f.sum()),NL=64-max(map(abs,W))//2,degree=max(int(i).bit_count() for i in idx[anf==1]),current=float(np.mean(f!=f[idx^64])),history=float(np.mean(f!=f[idx^1])),copy=float(np.mean(f==x[:,6])),joint4=float(np.mean(f.reshape(8,16).sum(1)%2))))
 return ret
# GF2 basis for joint affine forms. Under uniform messages, basis values are iid bits.
def coeffs(forms):
 basis={}; masks=[]
 for f in forms:
  c=0
  while f:
   pivot=f.bit_length()-1
   if pivot not in basis:
    v=1<<len(basis);basis[pivot]=(f,v);c^=v;break
   g,v=basis[pivot];f^=g;c^=v
  masks.append(c)
 return len(basis),masks

def e1(k):
 sc=schedule(p.fixture('sac-key',k));w=np.array(sc.weights);b=np.array(sc.biases); perms=sc.p[0]; dest=sc.q[0]; masks=sc.masks[0]; vals=[]
 for i in range(256):
  ns=[i,(i+7)%256,(i+1)%256,(i-1)%256]; js=[0,2,4,5]; target=dest[i]
  if target not in ns:continue
  forms=[]
  for j in ns:
   forms.extend([1<<j,1<<(256+j),1<<((j-7)%256),1<<(256+(j-7)%256),1<<((j-1)%256),1<<((j+1)%256), (1<<(256+perms[j]))^(1<<(256+perms[(j-1)%256]))^(1<<(256+perms[(j-7)%256]))])
  rank,cf=coeffs(forms); hits=0; total=1<<rank
  for start in range(0,total,1<<17):
   z=np.arange(start,min(start+(1<<17),total),dtype=np.uint32); ok=np.ones(len(z),bool)
   for l,(j,tap) in enumerate(zip(ns,js)):
    v=[(np.bitwise_count(z&np.uint32(c))&1).astype(np.int16) for c in cf[7*l:7*l+7]]; v[6]^=masks[j];s=3*(2*v[6]-1)+b[j]+sum(w[j,t]*(2*v[t]-1) for t in range(6));sp=s-2*w[j,tap]*(2*v[tap]-1);chg=(s>0)^(sp>0);ok&=(chg==(j==target))
   hits+=int(ok.sum())
  vals.append(dict(bit=i,target=int(target),rank=rank,hits=hits,total=total,probability=hits/total))
 m=np.frombuffer(p.fixture('sac-messages',k,128*64),np.uint8).reshape(128,64); empirical=len(q.first_candidates(m,sc)); return dict(key=k,candidates=vals,expected=128*sum(v['probability'] for v in vals),observed=empirical)
def double(arg):
 kind,k=arg; key=p.fixture(kind+'-key',k);m=np.frombuffer(p.fixture('sac-messages',k,128*64),np.uint8).reshape(128,64) if kind=='sac' else st.messages(k);sc=schedule(key);s=p.schedule(key);x=p.bitslice(m);base=p.evaluate(key,s,x,0); counts=np.zeros((3,257),np.int64);zero=[]
 for i in range(256):
  xx=x.copy();xx[:,i]^=np.uint64(0xffffffffffffffff);xx[:,i+256]^=np.uint64(0xffffffffffffffff);d=p.evaluate(key,s,xx,0)^base;h=np.unpackbits(p.unslice(d),axis=-1).sum(-1)
  for j in range(3):counts[j]+=np.bincount(h[j].astype(int),minlength=257)
  for mi in np.flatnonzero((h==0).any(0)):
   m0=m[mi:mi+1].copy();m1=m0.copy();m1[0,i//8]^=1<<(7-i%8);m1[0,32+i//8]^=1<<(7-i%8);a,b,H,ff=q.init(np.concatenate([m0,m1]),sc);first=0;weights=[]
   for r in range(24):
    a,b,H,y=q.step(a,b,H,sc,r,0);o=q.project(a,b,ff);weights.append(int((o[0]^o[1]).sum()));
    if not first and all(np.array_equal(v[0],v[1]) for v in [a,b]+H):first=r+1
   assert weights[7]==h[0,mi] and weights[11]==h[1,mi] and weights[23]==h[2,mi];zero.append(dict(bit=i,message=int(mi),first_merge=first,weights=weights))
 return dict(cohort=kind,key=k,pairs=32768,hist=counts.tolist(),zero_cases=zero)
def temporal(k):
 rng=np.random.default_rng(np.random.SeedSequence([20261209081,k]));key=rng.bytes(64);sc,tabs=ts.setup(key);tabs['D5']=ts.table(5,np.array(sc.weights,np.int16),np.array(sc.biases,np.int16));rows=[]
 uniform=np.unpackbits(np.frombuffer(rng.bytes(64),np.uint8));half=np.unpackbits(np.frombuffer(rng.bytes(32),np.uint8));
 for name,msg in [('uniform',uniform),('duplicated',np.tile(half,2))]:
  ij=np.array([rng.choice(512,2,False) for _ in range(32)]);cubes=np.array([rng.choice(512,4,False) for _ in range(8)]);x=np.tile(msg,(673,1));x[1:513]^=np.eye(512,dtype=np.uint8);x[513+np.arange(32),ij[:,0]]^=1;x[513+np.arange(32),ij[:,1]]^=1
  for j,cube in enumerate(cubes):
   for v in range(16):
    for i in range(4):
     if v>>i&1:x[545+16*j+v,cube[i]]^=1
  for a in (1,3,5):
   o=ts.evaluate(x,sc,'D'+str(a),tabs['D'+str(a)])
   for r in (2,4,6,8,12):
    for j,read in enumerate(ts.READ):
     z=o[r][j];d=z[1:513]^z[0];m=z[0]^z[ij[:,0]+1]^z[ij[:,1]+1]^z[513:545];f=np.bitwise_xor.reduce(z[545:].reshape(8,16,256),axis=1);rows.append(dict(key=k,message_type=name,a=a,readout=read,round=r,mae=float(abs(d.mean(-1)-.5).mean()),mixed_mae=float(abs(m.mean(-1)-.5).mean()),fourth_mae=float(abs(f.mean(-1)-.5).mean())))
 return rows
def nist():
 rows=list(csv.DictReader((ROOT/'results/nist/per_subtest_official.csv').open())); out={}
 for name,rr in [('all',rows),('nonoverlap',[x for x in rows if x['family']=='NonOverlappingTemplate'])]:
  q=[float(binom.cdf(int(x['min_pass'])-1,int(x['applicable']),.99)) for x in rr]; n=sum(x['proportion_flag']=='True' for x in rr); dist=np.array([1.])
  for pp in q:dist=np.convolve(dist,[1-pp,pp])
  out[name]=dict(n=len(rr),observed=n,expected=sum(q),tail_independence=float(dist[n:].sum()))
 return out

def intersection():
 tr=json.loads((ROOT/'generated/merge_traces.json').read_text());out={}
 for kind in ('sac','structured'):
  v=[r for r in tr if r['cohort']==kind];a={(r['key'],r['message'],r['bit']) for r in v if r['first_cancel'] and all(r['equal_y'][1:3])};b={(r['key'],r['message'],r['bit']) for r in v if r['weights'][7]<=64};out[kind]=dict(through_Y3=len(a),low_R8=len(b),intersection=len(a&b),first_only=len(a-b),low_only=len(b-a))
 return out
if __name__=='__main__':
 mode=sys.argv[1]
 if mode=='local':write('local.json',local())
 elif mode=='nist':write('nist_expectation.json',nist())
 elif mode=='intersection':write('intersection.json',intersection())
 elif mode=='e1':
  with ProcessPoolExecutor(4) as e:r=list(e.map(e1,range(16)))
  write('e1.json',dict(keys=r,expected=sum(x['expected'] for x in r),observed=sum(x['observed'] for x in r)))
 elif mode=='double':
  with ProcessPoolExecutor(4) as e:r=list(e.map(double,itertools.product(('sac','structured'),range(16))))
  write('double.json',r)
 elif mode=='temporal':
  with ProcessPoolExecutor(4) as e:r=[x for sub in e.map(temporal,range(16)) for x in sub]
  write('temporal_rows.json',r);rng=np.random.default_rng(20261209082);sample=rng.integers(0,16,(10000,16));s=[]
  for a,read,round in itertools.product((1,3,5),ts.READ,(2,4,6,8,12)):
   v=[x for x in r if (x['a'],x['readout'],x['round'])==(a,read,round)];o=dict(a=a,readout=read,round=round)
   for field in ('mae','mixed_mae','fourth_mae'):
    k=np.array([np.mean([x[field] for x in v if x['key']==i])*100 for i in range(16)]);o[field]=dict(mean=float(k.mean()),ci=np.quantile(k[sample].mean(1),[.025,.975]).tolist())
   s.append(o)
  write('temporal_summary.json',s)
