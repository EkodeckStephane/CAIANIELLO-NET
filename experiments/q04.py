import numpy as np, pathlib, hashlib as H, json, csv, sys, itertools
import production as p
import structured as st
from dseed import schedule, trace
OUT=p.OUT; OLD=p.OUT
N=256; IDX=np.arange(N); R=(8,12,24)
def fixture(label,i,n=64):return H.shake_256(b'CAIANIELLO-NET/Q04/v1/'+label.encode()+b'\0'+i.to_bytes(8,'big')).digest(n)
def init(m,sc):
 x=np.unpackbits(m,axis=1);z=x^np.unpackbits(np.frombuffer(sc.key,np.uint8));a,b=z[:,:N],z[:,N:];return a,b,[a,b,np.roll(a,7,1),np.roll(b,7,1)],x[:,:N]^x[:,N:]
def drive(b,sc,r):
 v=b[:,sc.p[r]];return v^np.roll(v,1,1)^np.roll(v,7,1)^np.array(sc.masks[r],np.uint8)
def taps(h,u,mode):
 t=h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]
 if mode==2:t=[h[0]]+[np.roll(h[0],j,1) for j in (2,3,4)]+t[4:]
 if mode==4:t=[np.roll(u,j,1) for j in (1,3,5,7,11,13)]
 return t
def calc(u,t,sc,mode):
 if mode==5:return np.bitwise_xor.reduce(np.stack([u]+t),axis=0)
 if mode==3:return t[3]^u^(sum(t[j] for j in (0,1,2,4,5))>=3)
 w=np.array(sc.weights,np.int16);return (3*(2*u.astype(np.int16)-1)+sum(w[:,j]*(2*v.astype(np.int16)-1) for j,v in enumerate(t))+np.array(sc.biases)>0).astype(np.uint8)
def step(a,b,h,sc,r,mode):
 u=drive(b,sc,r);y=calc(u,taps(h,u,mode),sc,mode);return b,a^y[:,sc.q[r]],h if mode==1 else [y]+h[:3],y
def project(a,b,ff):
 w=a^b^ff;return w^np.roll(w,168,1)^np.roll(w,248,1)
def decode(out,sc):
 # L inverse = L^15 because L^16=I; undo q and fixed key constant
 for _ in range(15):out=out^np.roll(out,168,1)^np.roll(out,248,1)
 k=np.unpackbits(np.frombuffer(sc.key,np.uint8));return (out^k[:N]^k[N:])[:,np.argsort(sc.q[0])]
def pairtrace(m,bit,msg,sc,last=24):
 n=len(bit);m0=m[msg].copy();m1=m0.copy();m1[np.arange(n),bit//8]^=(1<<(7-bit%8)).astype(np.uint8);a,b,h,ff=init(np.concatenate([m0,m1]),sc);halves=[];hist=[];ys=[];outs=[]
 for r in range(last):
  a,b,h,y=step(a,b,h,sc,r,0);halves.append(((a[:n]==a[n:]).all(1)&(b[:n]==b[n:]).all(1)));hist.append(np.stack([(v[:n]==v[n:]).all(1) for v in h],1));ys.append((y[:n]==y[n:]).all(1));o=project(a,b,ff);outs.append((o[:n]^o[n:]).sum(1))
 return np.array(halves).T,np.array(hist).transpose(1,0,2),np.array(ys).T,np.array(outs).T
# Evaluate first-round cancellation condition exactly for all left-half flips; local affected neurons only.
def first_candidates(m,sc):
 a,b,h,ff=init(m,sc);u=drive(b,sc,0);t=taps(h,u,0);w=np.array(sc.weights,np.int16);base=3*(2*u.astype(np.int16)-1)+sum(w[:,j]*(2*v.astype(np.int16)-1) for j,v in enumerate(t))+np.array(sc.biases);y=base>0;rows=[]
 for i in range(N):
  ns=np.array([i,(i+7)%N,(i+1)%N,(i-1)%N]);js=np.array([0,2,4,5]);target=sc.q[0][i]
  if target not in ns:continue
  vals=np.stack([t[j][:,q] for q,j in zip(ns,js)],1).astype(np.int16);new=base[:,ns]-2*w[ns,js]*(2*vals-1);chg=(new>0)^y[:,ns];ok=(chg.sum(1)==1)&chg[:,np.where(ns==target)[0][0]]
  rows.extend((i,int(v)) for v in np.flatnonzero(ok))
 return np.array(rows,dtype=int).reshape(-1,2)
def old_audit():
 rows=[];summary={}
 for kind in ['sac','structured']:
  for i in range(16):
   k=p.fixture(kind+'-key',i);sc=schedule(k);m=np.frombuffer(p.fixture('sac-messages',i,128*64),np.uint8).reshape(128,64) if kind=='sac' else st.messages(i)
   meta=json.loads((OLD/f'{kind}_{i:02}.json').read_text());assert k.hex()==meta['key'] and H.sha256(m).hexdigest()==meta['messages_sha256'];d=np.load(OLD/f'{kind}_{i:02}.npz')['hamming'][0];low=np.argwhere(d[0]<=64);can=first_candidates(m,sc);pairs=np.unique(np.concatenate([low,can]),axis=0)
   if len(pairs):
    bit,msg=pairs.T;half,hist,ys,hd=pairtrace(m,bit,msg,sc);assert np.array_equal(hd[:,[7,11,23]],d[:,bit,msg].T);merged=half&hist.all(2);pred=half[:,0]&ys[:,1:5].all(1);assert np.array_equal(pred,merged[:,4]);assert np.array_equal(half[:,0],np.array([tuple(v) in set(map(tuple,can)) for v in pairs]));assert np.all(hd[merged]==3);assert np.all(bit[merged[:,4]]<256)
    for j,(b,mi) in enumerate(pairs):
     rows.append(dict(cohort=kind,key=i,message=int(mi),bit=int(b),first_cancel=bool(half[j,0]),y2_y5_equal=bool(ys[j,1:5].all()),merge_R5=bool(merged[j,4]),first_merge=int(np.argmax(merged[j])+1) if merged[j].any() else 0,weights=hd[j].tolist(),equal_y=ys[j].astype(int).tolist(),equal_halves=half[j].astype(int).tolist()))
   print(kind,i,'candidates',len(can),'low',len(low),flush=True)
 for kind in ['sac','structured']:
  t=[r for r in rows if r['cohort']==kind];c=[r for r in t if r['first_cancel']];me=[r for r in t if r['merge_R5']];summary[kind]=dict(perturbations=16*128*512,first_cancel=len(c),merge_R5=len(me),merge_other=sum(r['first_merge'] not in (0,5) for r in t),low_R8=sum(r['weights'][7]<=64 for r in t),weight3_R8=sum(r['weights'][7]==3 for r in t),by_key=[dict(key=i,cancel=sum(r['key']==i for r in c),merge=sum(r['key']==i for r in me)) for i in range(16)],survival_equal_y=[sum(all(r['equal_y'][1:j]) for r in c) for j in range(1,6)])
 (OUT/'merge_traces.json').write_text(json.dumps(rows,indent=1));(OUT/'merge_summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)
def fresh(i):
 k=fixture('key',i);sc=schedule(k);s=p.schedule(k);assert sc.encode()==s.tobytes();rng=np.random.default_rng(int.from_bytes(fixture('pairs',i,8),'big'));m=np.frombuffer(fixture('messages',i,16*64),np.uint8).reshape(16,64);pairs=np.array(list(itertools.combinations(range(512),2)),np.int16);chosen=np.stack([pairs[rng.choice(len(pairs),64,replace=False)] for _ in m]);x=np.repeat(m,64,axis=0);ij=chosen.reshape(-1,2);v=[x.copy() for _ in range(4)];ix=np.arange(len(x));
 for a in (1,3):v[a][ix,ij[:,0]//8]^=(1<<(7-ij[:,0]%8)).astype(np.uint8)
 for a in (2,3):v[a][ix,ij[:,1]//8]^=(1<<(7-ij[:,1]%8)).astype(np.uint8)
 batch=p.bitslice(np.concatenate(v));weights=[]
 for mode in range(6):
  raw=p.raw(k,s,batch,mode).reshape(3,4,len(x),32);diff=np.bitwise_xor.reduce(raw,axis=1);weights.append(np.unpackbits(diff,axis=-1).sum(-1).reshape(3,16,64))
 np.savez_compressed(OUT/f'fresh_{i:02}.npz',weights=np.array(weights),pairs=chosen,messages=m,key=np.frombuffer(k,np.uint8));print('fresh',i,flush=True)
def cubes(i):
 k=fixture('key',i);sc=schedule(k);rng=np.random.default_rng(int.from_bytes(fixture('neurons',i,8),'big'));m=np.frombuffer(fixture('messages',i,16*64),np.uint8).reshape(16,64)[:2];base=np.unpackbits(m,axis=1);bias=np.array(sc.biases);targets=np.concatenate([rng.choice(np.flatnonzero(bias==b),4,replace=False) for b in [-2,0,2]]);verts=((np.arange(128)[:,None]>>np.arange(7))&1).astype(np.uint8);rows=[];checks=0;inter=[]
 for mi in range(2):
  for neuron in targets:
   j=int(neuron);u_pos=[sc.p[0][q%N]+N for q in (j,j-1,j-7)];own=[j,N+j,(j-7)%N,N+(j-7)%N,(j-1)%N,(j+1)%N];spare=next(q for q in u_pos if q not in own);dirs=np.zeros((7,512),np.uint8)
   for a,q in enumerate(own):dirs[a,q]=1;dirs[a,spare]=int(q in u_pos)
   dirs[6,spare]=1;msgs=np.packbits(base[mi]^(verts@dirs%2),axis=1);a,b,h,ff=init(msgs,sc);u=drive(b,sc,0);t=taps(h,u,0);local=np.stack([z[:,j] for z in t]+[u[:,j]],1);assert np.array_equal(local^local[0],verts)
   for mode in range(6):
    aa,bb,hh,y=step(a,b,h,sc,0,mode);dec=decode(project(aa,bb,ff),sc)[:,j];assert np.array_equal(dec,y[:,j]);checks+=128
    if mode in (0,1):
     expect=np.array([int(3*(2*int(row[6])-1)+sum(w*(2*int(z)-1) for w,z in zip(sc.weights[j],row[:6]))+sc.biases[j]>0) for row in local]);assert np.array_equal(dec,expect)
    der=np.bitwise_xor.reduce(dec.reshape(8,16),axis=1);assert der.sum()==((6 if bias[j]==0 else 5) if mode in (0,1) else 0);rows.append(dict(key=i,message=mi,neuron=j,bias=int(bias[j]),mode=p.MODES[mode],fourth_nonzero=int(der.sum()),directions=[np.flatnonzero(z).tolist() for z in dirs]))
   # internal state interventions, on actual per-mode contexts and conditional full output
   for mode in (0,2,3):
    a,b,h,ff=init(m[mi:mi+1],sc)
    for r in range(8):
     if r in (4,7):
      aa=np.repeat(a,16,0);bb=np.repeat(b,16,0);hh=[np.repeat(z,16,0) for z in h];f=np.repeat(ff,16,0)
      for l in range(4):hh[l][:,j]^=((np.arange(16)>>l)&1).astype(np.uint8)
      aaa,bbb,hhh,y=step(aa,bb,hh,sc,r,mode);der=np.bitwise_xor.reduce(project(aaa,bbb,f),axis=0);dy=int(np.bitwise_xor.reduce(y[:,j]));e=np.zeros((1,N),np.uint8);e[0,np.argsort(sc.q[r])[j]]=dy;expect=e^np.roll(e,168,1)^np.roll(e,248,1);assert np.array_equal(der,expect[0]);uu=drive(b,sc,r)[0,j];c=3*(2*int(uu)-1)+sc.weights[j][4]*(2*int(h[0][0,(j-1)%N])-1)+sc.weights[j][5]*(2*int(h[0][0,(j+1)%N])-1)+int(bias[j]);assert dy==(int(abs(c)<=3) if mode==0 else 0);inter.append(dict(key=i,message=mi,neuron=j,mode=p.MODES[mode],round=r+1,derivative=dy))
     a,b,h,_=step(a,b,h,sc,r,mode)
 (OUT/f'cubes_{i:02}.json').write_text(json.dumps(dict(rows=rows,interventions=inter,decoded_checks=checks),indent=1));print('cubes',i,checks,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='old':old_audit()
 else:
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(max_workers=4) as e:list(e.map(fresh if sys.argv[1]=='fresh' else cubes,range(8)))
