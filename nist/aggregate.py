import json,csv,math,re
from pathlib import Path
import numpy as np
from scipy.special import gammaincc
from collections import defaultdict
P=Path(__file__).resolve().parent
I=P
O=P/'aggregated'; O.mkdir(exist_ok=True)
templates=[''.join(s.split()) for s in (P/'sts-2.1.2/sts-2.1.2/templates/template9').read_text().splitlines() if s.strip()];assert len(templates)==148
names={x:[x] for x in ['Frequency','BlockFrequency','Runs','LongestRun','Rank','OverlappingTemplate','Universal','ApproximateEntropy','LinearComplexity']}
names.update({'CumulativeSums':['CumulativeSums/forward','CumulativeSums/reverse'],'FFT':['SpectralDFT'],'NonOverlappingTemplate':['NonOverlappingTemplate/'+t for t in templates],'Serial':['Serial/delta1','Serial/delta2'],'RandomExcursions':[f'RandomExcursions/{x:+d}' for x in [-4,-3,-2,-1,1,2,3,4]],'RandomExcursionsVariant':[f'RandomExcursionsVariant/{x:+d}' for x in range(-9,10) if x]})
rows=[]; diff=defaultdict(list); allp=[]; disagreement=[]
for k in range(4):
 old=json.loads((I/f'key_{k}_pvalues.json').read_text()); records=[]
 for a in range(0,100,10):
  d=P/f'K{k}_{a:03d}/experiments/AlgorithmTesting'; cycles=list(map(int,re.findall(r'Number Of Cycles \(J\)\s*=\s*(\d+)',(d/'RandomExcursions/stats.txt').read_text())));assert len(cycles)==10
  z=[{'key':k,'sequence':a+i,'cycles':j,'p':{}} for i,j in enumerate(cycles)]
  for f,tt in names.items():
   v=np.array([float(x) for x in (d/f/'results.txt').read_text().split()]).reshape(10,len(tt));assert np.isfinite(v).all() and ((0<=v)&(v<=1)).all()
   for i,r in enumerate(z):
    for t,p in zip(tt,v[i]): r['p'][t]=None if f.startswith('RandomExcursions') and r['cycles']<500 else float(p)
  records.extend(z)
 for r,s in zip(records,old):
  assert r['sequence']==s['sequence'] and r['cycles']==s['cycles'] and set(r['p'])==set(s['p'])
  for t,p in r['p'].items():
   q=s['p'][t];assert (p is None)==(q is None)
   if p is not None:
    diff[t.split('/')[0]].append(abs(p-q))
    if (p>=.01)!=(q>=.01):disagreement.append({'key':k,'sequence':r['sequence'],'test':t,'sts':p,'independent':q})
 for t in records[0]['p']:
  p=np.array([r['p'][t] for r in records if r['p'][t] is not None]);n=len(p);passed=int((p>=.01).sum());lower=.99-3*math.sqrt(.99*.01/n) if n else None;h=np.histogram(p,bins=np.linspace(0,1,11))[0];pu=float(gammaincc(4.5,((h-n/10)**2/(n/10)).sum()/2)) if n>=55 else None
  row={'key':k,'test':t,'family':t.split('/')[0],'applicable':n,'excluded':100-n,'passed':passed,'proportion':passed/n if n else None,'lower_3sigma':lower,'min_pass':math.ceil(n*lower) if n else None,'uniformity_p':pu,'proportion_flag':n>0 and passed/n<lower,'uniformity_flag':pu is not None and pu<.0001,'uniformity_insufficient':n<55};row.update({f'bin_{i}':int(v) for i,v in enumerate(h)});rows.append(row)
 allp.extend(records)
with (O/'per_subtest_official.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(O/'pvalues_official.json').write_text(json.dumps(allp))
fam={f:{'rows':len(rr),'proportion_flags':sum(r['proportion_flag'] for r in rr),'uniformity_flags':sum(r['uniformity_flag'] for r in rr),'insufficient_uniformity':sum(r['uniformity_insufficient'] for r in rr),'max_abs_pvalue_difference':max(diff[f]),'mean_abs_pvalue_difference':float(np.mean(diff[f])),'compared_pvalues':len(diff[f])} for f in diff for rr in [[r for r in rows if r['family']==f]]}
report={'rows':len(rows),'proportion_flags':sum(r['proportion_flag'] for r in rows),'uniformity_flags':sum(r['uniformity_flag'] for r in rows),'insufficient_uniformity':sum(r['uniformity_insufficient'] for r in rows),'pvalues_compared':sum(map(len,diff.values())),'decision_disagreements':disagreement,'families':fam}
(O/'summary_official.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
