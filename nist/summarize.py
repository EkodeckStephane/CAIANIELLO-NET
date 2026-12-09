import json,csv,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import gammaincc
from run import EXACT_OVERLAP
P=Path(__file__).parent
rows=[];fam=defaultdict(list)
for k in range(4):
 a=json.loads((P/f'key_{k}_pvalues.json').read_text());assert len(a)==100
 for t in a[0]['p']:
  p=np.array([r['p'][t] for r in a if r['p'][t] is not None]);n=len(p);passed=int((p>=.01).sum());lower=.99-3*math.sqrt(.99*.01/n) if n else None
  h=np.histogram(p,bins=np.linspace(0,1,11))[0];pu=float(gammaincc(4.5,((h-n/10)**2/(n/10)).sum()/2)) if n>=55 else None
  row={'key':k,'test':t,'family':t.split('/')[0],'applicable':n,'excluded':100-n,'passed':passed,'proportion':passed/n if n else None,'lower_3sigma':lower,'min_pass':math.ceil(n*lower) if n else None,'uniformity_p':pu,'proportion_flag':n>0 and passed/n<lower,'uniformity_flag':pu is not None and pu<.0001,'uniformity_insufficient':n<55}
  row.update({f'bin_{i}':int(v) for i,v in enumerate(h)});rows.append(row);fam[t.split('/')[0]].append(row)
with (P/'per_subtest.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
summary=[]
for name,a in fam.items():
 summary.append({'family':name,'subtests_per_key':len(a)//4,'rows':len(a),'applicable_range':[min(r['applicable'] for r in a),max(r['applicable'] for r in a)],'pass_range':[min(r['proportion'] for r in a),max(r['proportion'] for r in a)],'min_uniformity':min((r['uniformity_p'] for r in a if r['uniformity_p'] is not None),default=None),'proportion_flags':sum(r['proportion_flag'] for r in a),'uniformity_flags':sum(r['uniformity_flag'] for r in a),'insufficient_uniformity':sum(r['uniformity_insufficient'] for r in a)})
report={'rows':len(rows),'families':summary,'proportion_flags':[r for r in rows if r['proportion_flag']],'uniformity_flags':[r for r in rows if r['uniformity_flag']],'insufficient_uniformity':sum(r['uniformity_insufficient'] for r in rows),'overlap_probabilities':EXACT_OVERLAP.tolist(),'reference_max_error':max(r['abs_error'] for r in json.loads((P/'validation.json').read_text()))}
(P/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
