import production as p
import numpy as np, json, hashlib as H, math, csv, platform
from scipy.stats import binom, binomtest
from pathlib import Path
root=p.ROOT;out=p.OUT; result={}; rng=np.random.default_rng(202612080301)
for kind in ('sac','key'):
 data=[np.load(out/f'{kind}_{i:02}.npz') for i in range(16)];c=np.stack([d['counts'] for d in data]);hd=np.stack([d['hamming'] for d in data]);pooled=c.sum(0,dtype=np.uint16);np.savez_compressed(out/f'{kind}_pooled.npz',counts=pooled,row_means=pooled.mean(-1)/2048,column_means=pooled.mean(-2)/2048)
 # IID marginal reference exact E|X/n-.5|, not a model of all cell dependence
 null={str(n):float(np.dot(np.abs(np.arange(n+1)/n-.5),binom.pmf(np.arange(n+1),n,.5))) for n in (128,2048)}
 rows=[];bs=rng.integers(0,16,(10000,16));pkey=c/128;pp=pooled/2048;err=np.abs(pkey-.5).mean(axis=(-1,-2));
 for a,mode in enumerate(p.MODES):
  for j,r in enumerate(p.R):
   z=pp[a,j];h=hd[:,a,j];errkey=err[:,a,j];delta=err[:,a,j]-err[:,0,j];d=delta[bs].mean(1); hist=np.bincount(h.ravel(),minlength=257);kc=c[:,a,j];count=pooled[a,j];mx=float(np.abs(z-.5).max());q=np.quantile(np.abs(z-.5),[.5,.95,.99]);# Bonferroni exact binomial test for pooled cell counts, diagnostic only (assumption independent messages)
   ps=2*binom.cdf(np.minimum(count,2048-count),2048,.5);sig=int((ps<.05/(512*256)).sum());
   row=dict(mode=mode,round=r,mean=float(z.mean()),pooled_mae=float(np.abs(z-.5).mean()),per_key_mae=float(errkey.mean()),per_key_mae_min=float(errkey.min()),per_key_mae_max=float(errkey.max()),max_abs_bias=mx,abs_bias_quantiles=q.tolist(),row_min=float(z.mean(1).min()),row_max=float(z.mean(1).max()),column_min=float(z.mean(0).min()),column_max=float(z.mean(0).max()),hd_mean=float(h.mean()),hd_sd=float(h.std()),hd_min=int(h.min()),hd_max=int(h.max()),zero_differences=int(hist[0]),hd_hist=hist.tolist(),bonferroni_flagged=sig,paired_gain_D_over_control=float(delta.mean()),paired_gain_CI=np.quantile(d,[.025,.975]).tolist());rows.append(row)
 result[kind]=dict(keys=16,messages_per_key=128,counts_per_cell_pooled=2048,ideal_marginal_mae=null,rows=rows)
 # Metadata checks
 if kind=='key':
  allfp=[];base=[];same=[];for_keys=[]
  for i in range(16):
   v=json.loads((out/f'key_{i:02}.json').read_text());f=v['perturbed_schedule_sha256'];allfp+=f;base.append(v['schedule_sha256']);same.append(sum(x==base[-1] for x in f));for_keys.append(len(set(f)))
  result[kind]['fingerprints']=dict(total=len(allfp),unique=len(set(allfp)),equal_to_own_base=sum(same),distinct_per_base=for_keys,distinct_including_bases=len(set(allfp+base)))
 print(kind,'IID reference',null)
 for row in rows:
  if row['round']==8:print(row['mode'],*[round(row[k]*100,4) for k in ('mean','pooled_mae','per_key_mae','max_abs_bias')], 'hd',round(row['hd_sd'],3),row['hd_min'],row['hd_max'],'zero',row['zero_differences'],'flag',row['bonferroni_flagged'])
result['nist']={'status':'streams generated; see NIST workflow for statistical testing','keys':[]}
for i in range(4):
 f=out/f'nist_key_{i}.bin';m=json.loads((out/f'nist_key_{i}.json').read_text());raw=f.read_bytes();assert len(raw)==12500000 and H.sha256(raw).hexdigest()==m['sha256'];k=bytes.fromhex(m['key']);s=p.schedule(k)
 for j in (0,99):
  messages=p.fixture(f'nist-messages-{i}',j,3907*64);x=messages[:64];from dseed import trace,schedule; assert trace(x,schedule(k),8)[8]==raw[j*125000:j*125000+32]
 m['ones']=int(p.POP[np.frombuffer(raw,np.uint8)].sum());result['nist']['keys'].append(m)
result['environment']={'python':platform.python_version(),'numpy':np.__version__,'platform':platform.platform()}
(out/'summary.json').write_text(json.dumps(result,indent=2));
with (out/'summary.csv').open('w') as f:
 keys=['mode','round','mean','pooled_mae','per_key_mae','max_abs_bias','row_min','row_max','column_min','column_max','hd_mean','hd_sd','hd_min','hd_max','zero_differences','bonferroni_flagged','paired_gain_D_over_control','paired_gain_CI'];w=csv.DictWriter(f,fieldnames=['campaign']+keys);w.writeheader();
 for kind in ('sac','key'):
  for row in result[kind]['rows']:w.writerow(dict(campaign=kind,**{k:row[k] for k in keys}))
print('fingerprints',result['key']['fingerprints']);print('NIST ones',[(k['ones'],k['distinct_messages']) for k in result['nist']['keys']])
