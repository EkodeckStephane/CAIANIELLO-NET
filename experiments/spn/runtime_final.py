from spn import *
import statistics,platform
sys.path.insert(0,str(ROOT.parents[1]/'src'))
import dseed,dseed_batch

def d_final(m,sc,prepared,r):
 x=np.unpackbits(m,axis=1);z=x^np.unpackbits(np.frombuffer(sc.key,np.uint8));a,b=z[:,:256].copy(),z[:,256:].copy();h=[a.copy(),b.copy(),np.roll(a,7,1),np.roll(b,7,1)];ff=x[:,:256]^x[:,256:];p,q,mask,tab=prepared;ii=np.arange(256)
 for j in range(r):
  v=b[:,p[j]];u=v^np.roll(v,1,1)^np.roll(v,7,1)^mask[j];ix=u<<6
  for l,t in enumerate(h+[np.roll(h[0],1,1),np.roll(h[0],-1,1)]):ix|=t<<l
  y=tab[ii,ix];a,b=b,a^y[:,q[j]];h=[y]+h[:3]
 w=a^b^ff;return np.packbits(w^np.roll(w,168,1)^np.roll(w,248,1),axis=1)
rows=[];n=0
# Same protocol, no intermediate checkpoints; prepare all parameters outside timing.
for k in range(4):
 key=fixture('sac-key',k);m=np.frombuffer(fixture('runtime-messages',k,512*64),np.uint8).reshape(512,64);sc,tab=setup(key);ds=dseed.schedule(key);prep=dseed_batch.prepare(ds)
 for r in (4,6,8,12,24):
  assert np.array_equal(d_final(m,ds,prep,r),dseed_batch.batch(m,ds,r,prep)[r]);n+=len(m)
  funcs={'D_seed':lambda:d_final(m,ds,prep,r),'full':lambda:batch(m,sc,tab,'full',r),'no_feedback':lambda:batch(m,sc,tab,'no_feedback',r)}
  t={x:[] for x in funcs}
  for fn in funcs.values():fn()
  for j in range(7):
   for mode in np.roll(list(funcs),j%3):
    start=time.perf_counter();funcs[mode]();t[mode].append((time.perf_counter()-start)*1e3)
  rows.extend(dict(key=k,round=r,mode=mode,ms=vals,median=statistics.median(vals)) for mode,vals in t.items())
med={f'{mode}_{r}':statistics.median([x['median'] for x in rows if x['mode']==mode and x['round']==r]) for r in (4,6,8,12,24) for mode in ['D_seed']+MODES};print(n,med);(ROOT/'runtime_final.json').write_text(json.dumps(dict(matches=n,medians=med,raw=rows,note='Final checkpoint only, NumPy, precomputed schedules, four keys; descriptive, not equal hardware cost'),indent=2))
