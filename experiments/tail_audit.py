import production as p
import numpy as np, json,csv, math
from scipy.stats import binom
from dseed import schedule
from dseed_batch import prepare
rows=[];cases=[]
for i in range(16):
 d=np.load(p.OUT/f'sac_{i:02}.npz')['hamming'];aidx=np.argwhere(d[0,0]<=64);k=p.fixture('sac-key',i);m=np.frombuffer(p.fixture('sac-messages',i,128*64),np.uint8).reshape(128,64);bidx,mi=aidx.T if len(aidx) else ([],[])
 if not len(aidx):continue
 m0=m[mi].copy();m1=m0.copy();m1[np.arange(len(mi)),bidx//8]^=(1<<(7-bidx%8)).astype(np.uint8);x=np.unpackbits(np.concatenate([m0,m1]),axis=1);n=len(mi);sc=schedule(k);ps,qs,masks,tab=prepare(sc);z=x^np.unpackbits(np.frombuffer(k,np.uint8));a,b=z[:,:256].copy(),z[:,256:].copy();h=[a.copy(),b.copy(),np.roll(a,7,1),np.roll(b,7,1)];ff=x[:,:256]^x[:,256:];first=np.zeros(n,dtype=int);weights=[]
 for r in range(24):
  v=b[:,ps[r]];u=v^np.roll(v,1,1)^np.roll(v,7,1)^masks[r];ix=u<<6
  for j,t in enumerate(h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]):ix|=t<<j
  y=tab[np.arange(256),ix];a,b=b,a^y[:,qs[r]];h=[y]+h[:3];eq=np.ones(n,bool)
  for t in [a,b]+h:eq&=(t[:n]==t[n:]).all(1)
  first[(first==0)&eq]=r+1
  w=a^b^ff;out=w^np.roll(w,168,1)^np.roll(w,248,1);weights.append((out[:n]^out[n:]).sum(1))
 weights=np.array(weights).T
 for j,(bit,msg) in enumerate(aidx):
  assert np.array_equal(weights[j,[7,11,23]],d[0,:,bit,msg]);row=dict(key_index=i,message_index=int(msg),bit=int(bit),first_augmented_merge_round=int(first[j]),hamming_R8=int(weights[j,7]),hamming_R12=int(weights[j,11]),hamming_R24=int(weights[j,23]));rows.append(row)
  if first[j]:assert np.all(weights[j,first[j]-1:]==3)
  if weights[j,7]==3:cases.append(row)
with (p.OUT/'tail_cases.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s={str(r):{m:{'at_most_32':0,'at_most_64':0,'exactly_3':0,'zero':0} for m in p.MODES} for r in p.R}
for i in range(16):
 d=np.load(p.OUT/f'sac_{i:02}.npz')['hamming'];
 for a,m in enumerate(p.MODES):
  for j,r in enumerate(p.R):
   h=d[a,j];z=s[str(r)][m];z['at_most_32']+=int((h<=32).sum());z['at_most_64']+=int((h<=64).sum());z['exactly_3']+=int((h==3).sum());z['zero']+=int((h==0).sum())
merge=[r for r in rows if r['first_augmented_merge_round']];res=dict(low_weight_cases_R8=len(rows),R8_weight3_cases=len(cases),confirmed_merges=len(merge),R8_weight3_and_merged_by_R8=sum(0<r['first_augmented_merge_round']<=8 for r in cases),R12_weight3_and_merged_by_R12=sum(r['hamming_R12']==3 and 0<r['first_augmented_merge_round']<=12 for r in rows),merge_round_hist={str(j):sum(r['first_augmented_merge_round']==j for r in rows) for j in range(1,25)},counts=s,iid_expected_at_most_64=float(16*128*512*binom.cdf(64,256,.5)),iid_expected_at_most_32=float(16*128*512*binom.cdf(32,256,.5)))
(p.OUT/'tail_audit.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
