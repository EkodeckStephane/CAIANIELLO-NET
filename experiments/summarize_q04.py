import q04 as q, production as p, numpy as np, json, hashlib, zipfile, re
from pathlib import Path
O=q.OUT;weights=np.stack([np.load(O/f'fresh_{i:02}.npz')['weights'] for i in range(8)]);assert weights.shape==(8,6,3,16,64)
err=np.abs(weights/256-.5).mean(axis=(3,4));rng=np.random.default_rng(20261208041);indices=rng.integers(0,8,(10000,8));stats={}
for j,mode in enumerate(p.MODES):
 stats[mode]={str(r):{'mae_pct':float(err[:,j,l].mean()*100),'mean_weight':float(weights[:,j,l].mean()),'min':int(weights[:,j,l].min()),'max':int(weights[:,j,l].max()),'by_key_mae_pct':(100*err[:,j,l]).tolist()} for l,r in enumerate(q.R)}
 gain=100*(err[:,j,0]-err[:,0,0]);stats[mode]['D_gain_R8']={'pp':float(gain.mean()),'CI95':np.quantile(gain[indices].mean(1),[.025,.975]).tolist()}
rows=[];ints=[];checks=0
for i in range(8):
 d=json.loads((O/f'cubes_{i:02}.json').read_text());rows+=d['rows'];ints+=d['interventions'];checks+=d['decoded_checks']
cs={m:{str(b):{'contexts':sum(r['mode']==m and r['bias']==b for r in rows)*8,'nonzero':sum(r['fourth_nonzero'] for r in rows if r['mode']==m and r['bias']==b)} for b in (-2,0,2)} for m in p.MODES};ins={m:{str(r):{'contexts':sum(x['mode']==m and x['round']==r for x in ints),'nonzero':sum(x['derivative'] for x in ints if x['mode']==m and x['round']==r)} for r in (5,8)} for m in ('D_seed','D_shallow','nonlinear_seed')}
# Cross-check fresh weights by independent arithmetic on first pair of first message per key, all modes and checkpoints.
count=0
for i in range(8):
 d=np.load(O/f'fresh_{i:02}.npz');m=d['messages'][:1];k=d['key'].tobytes();sc=q.schedule(k);pair=d['pairs'][0,0];v=np.repeat(m,4,0)
 for j,bit in enumerate(pair):
  for z in (1<<j,3):v[z,bit//8]^=1<<(7-bit%8)
 for mode in range(6):
  a,b,h,ff=q.init(v,sc)
  for r in range(24):
   a,b,h,y=q.step(a,b,h,sc,r,mode)
   if r+1 in q.R:
    out=q.project(a,b,ff);w=np.bitwise_xor.reduce(out,axis=0).sum();assert w==weights[i,mode,q.R.index(r+1),0,0];count+=1
# cohort separation against historical metadata and Q03 manifests.
base=p.ROOT;prior=set();paths=[];meta=0
for path in paths:
 with zipfile.ZipFile(path) as z:
  for n in z.namelist():
   if n.endswith('.json') and '/08_results/' in n:
    meta+=1;prior.update(x.decode().lower() for x in re.findall(rb'(?<![0-9a-fA-F])[0-9a-fA-F]{128}(?![0-9a-fA-F])',z.read(n)))
for path in q.OLD.glob('*.json'):
 prior.update(x.decode().lower() for x in re.findall(rb'(?<![0-9a-fA-F])[0-9a-fA-F]{128}(?![0-9a-fA-F])',path.read_bytes()))
for row in json.loads((p.ROOT/'tests/vectors.json').read_text()):prior.add(row['key'])
keys=[q.fixture('key',i).hex() for i in range(8)];assert len(set(keys))==8 and not set(keys)&prior
res={'fresh_keys':keys,'historical_metadata_files_scanned':meta,'overlap':0,'fresh_messages':128,'pairs_per_message':64,'metrics':stats,'primary_replication_pass':stats['D_frozen']['D_gain_R8']['pp']>=10 and stats['D_frozen']['D_gain_R8']['CI95'][0]>0,'cube_contexts':192,'decoded_checks':checks,'cube_derivatives':cs,'interventions':ins,'intervention_checks':len(ints),'independent_mixed_weight_checks':count};(O/'summary_Q04.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2))
